// Content script - Real-time cyberbullying detection
(function () {
  'use strict';

  const BLOCKED_CLASS = 'cb-shield-blocked';
  const BLOCK_ID_PREFIX = 'cb-block-';
  let blockCounter = 0;
  const LOCAL_ANALYSIS_TTL_MS = 120000;
  const NODE_RECHECK_TTL_MS = 30000;
  const MAX_TEXT_NODES_PER_SCAN = 18;
  /** Search feeds have many tweets; default cap was skipping visible bodies (see screen recording). */
  const MAX_TEXT_NODES_TWITTER_SEARCH = 36;
  const MAX_IMAGE_NODES_PER_SCAN = 8;
  const MAX_IMAGE_NODES_TWITTER = 24;
  const MAX_VIDEO_NODES_PER_SCAN = 6;
  const MAX_VIDEO_NODES_TWITTER = 12;
  const BACKEND_CALLS_PER_MINUTE = 42;
  const localAnalysisCache = new Map();
  const inFlightAnalysis = new Map();
  const blockedImageIds = new Set();
  const blockedVideoIds = new Set();
  const backendCallTimestamps = [];
  const videoAnalysisState = new Map();
  /** ResizeObserver so .cb-shield-img-wrapper matches laid-out img/video (X layout often breaks %/inset). */
  const mediaWrapperSizeObservers = new WeakMap();
  let twitterArticleObserver = null;
  const twitterArticlesObserved = new WeakSet();

  const SS_BLOCKED_IMG_IDS = 'cb_shield_blocked_img_ids_v1';
  const SS_BLOCKED_VID_IDS = 'cb_shield_blocked_vid_ids_v1';
  const SS_BLOCKED_TEXT_IDS = 'cb_shield_blocked_text_ids_v1';
  const SS_BLOCKED_IDS_CAP = 400;
  const blockedTextContentIds = new Set();

  function loadPersistedBlockedMediaIds() {
    try {
      const ij = sessionStorage.getItem(SS_BLOCKED_IMG_IDS);
      if (ij) {
        const a = JSON.parse(ij);
        if (Array.isArray(a)) a.slice(-SS_BLOCKED_IDS_CAP).forEach((x) => blockedImageIds.add(String(x)));
      }
      const vj = sessionStorage.getItem(SS_BLOCKED_VID_IDS);
      if (vj) {
        const a = JSON.parse(vj);
        if (Array.isArray(a)) a.slice(-SS_BLOCKED_IDS_CAP).forEach((x) => blockedVideoIds.add(String(x)));
      }
      const tj = sessionStorage.getItem(SS_BLOCKED_TEXT_IDS);
      if (tj) {
        const a = JSON.parse(tj);
        if (Array.isArray(a)) a.slice(-SS_BLOCKED_IDS_CAP).forEach((x) => blockedTextContentIds.add(String(x)));
      }
    } catch (e) {}
  }

  function syncPersistedBlockedMediaIds() {
    try {
      sessionStorage.setItem(SS_BLOCKED_IMG_IDS, JSON.stringify([...blockedImageIds].slice(-SS_BLOCKED_IDS_CAP)));
      sessionStorage.setItem(SS_BLOCKED_VID_IDS, JSON.stringify([...blockedVideoIds].slice(-SS_BLOCKED_IDS_CAP)));
    } catch (e) {}
  }

  function syncPersistedBlockedTextIds() {
    try {
      sessionStorage.setItem(SS_BLOCKED_TEXT_IDS, JSON.stringify([...blockedTextContentIds].slice(-SS_BLOCKED_IDS_CAP)));
    } catch (e) {}
  }

  loadPersistedBlockedMediaIds();

  function isExtensionValid() {
    try { return !!chrome?.runtime?.id; } catch (e) { return false; }
  }

  async function getSettings() {
    if (!isExtensionValid()) {
      return { enabled: true, textDetection: true, imageDetection: true, videoDetection: false };
    }
    return new Promise((resolve) => {
      try {
        chrome.storage.local.get(
          { enabled: true, textDetection: true, imageDetection: true, videoDetection: false },
          (d) => {
            try {
              resolve(d);
            } catch (e) {
              resolve({ enabled: true, textDetection: true, imageDetection: true, videoDetection: false });
            }
          }
        );
      } catch (e) {
        resolve({ enabled: true, textDetection: true, imageDetection: true, videoDetection: false });
      }
    });
  }

  function generateBlockId() {
    return BLOCK_ID_PREFIX + (++blockCounter) + '-' + Date.now();
  }

  async function analyzeText(text, contextText = '') {
    if (!isExtensionValid()) return { isBullying: false, matches: [] };
    return new Promise((resolve) => {
      try {
        chrome.runtime.sendMessage({ action: 'analyzeText', text, contextText }, (r) => {
          try { resolve(r || { isBullying: false, matches: [] }); } catch (e) { resolve({ isBullying: false, matches: [] }); }
        });
      } catch (e) {
        resolve({ isBullying: false, matches: [] });
      }
    });
  }

  function isElementProbablyVisible(el) {
    if (!el || typeof el.getBoundingClientRect !== 'function') return false;
    const rect = el.getBoundingClientRect();
    return rect.width > 0 && rect.height > 0 && rect.bottom > -200 && rect.top < (window.innerHeight + 400);
  }

  function consumeBackendBudget(count = 1) {
    const now = Date.now();
    while (backendCallTimestamps.length && (now - backendCallTimestamps[0]) > 60000) {
      backendCallTimestamps.shift();
    }
    if ((backendCallTimestamps.length + count) > BACKEND_CALLS_PER_MINUTE) return false;
    for (let i = 0; i < count; i++) backendCallTimestamps.push(now);
    return true;
  }

  async function analyzeTextSmart(text, contextText = '') {
    const key = contentHash(`${text}|ctx:${(contextText || '').slice(0, 150)}`);
    const now = Date.now();
    const cached = localAnalysisCache.get(key);
    if (cached && now - cached.ts < LOCAL_ANALYSIS_TTL_MS) {
      return cached.value;
    }
    if (inFlightAnalysis.has(key)) {
      return inFlightAnalysis.get(key);
    }
    const pending = analyzeText(text, contextText).then((result) => {
      localAnalysisCache.set(key, { ts: Date.now(), value: result || { isBullying: false, matches: [] } });
      if (localAnalysisCache.size > 1000) {
        const first = localAnalysisCache.keys().next().value;
        if (first) localAnalysisCache.delete(first);
      }
      inFlightAnalysis.delete(key);
      return result || { isBullying: false, matches: [] };
    }).catch(() => {
      inFlightAnalysis.delete(key);
      return { isBullying: false, matches: [] };
    });
    inFlightAnalysis.set(key, pending);
    return pending;
  }

  async function isRevealed(id) {
    if (!isExtensionValid()) return false;
    return new Promise((resolve) => {
      try {
        chrome.runtime.sendMessage({ action: 'isRevealed', id }, (r) => {
          try { resolve(r?.revealed ?? false); } catch (e) { resolve(false); }
        });
      } catch (e) {
        resolve(false);
      }
    });
  }

  async function analyzeImageModel(imageBase64, imageUrl, mediaType = 'image', contextText = '') {
    if (!isExtensionValid()) return { isBullying: false };
    return new Promise((resolve) => {
      try {
        chrome.runtime.sendMessage(
          { action: 'analyzeImage', imageBase64, imageUrl, mediaType, contextText },
          (r) => resolve(r || { isBullying: false })
        );
      } catch (e) {
        resolve({ isBullying: false });
      }
    });
  }

  async function extractImageDataUrl(img) {
    try {
      if (!img || !img.complete || img.naturalWidth <= 0 || img.naturalHeight <= 0) return null;
      const maxSide = 224;
      const scale = Math.min(1, maxSide / Math.max(img.naturalWidth, img.naturalHeight));
      const w = Math.max(1, Math.round(img.naturalWidth * scale));
      const h = Math.max(1, Math.round(img.naturalHeight * scale));
      const canvas = document.createElement('canvas');
      canvas.width = w;
      canvas.height = h;
      const ctx = canvas.getContext('2d', { willReadFrequently: true });
      if (!ctx) return null;
      ctx.drawImage(img, 0, 0, w, h);
      return canvas.toDataURL('image/jpeg', 0.85);
    } catch (e) {
      return null;
    }
  }

  function contentHash(str) {
    let h = 0;
    const s = (str || '').substring(0, 500);
    for (let i = 0; i < s.length; i++) h = ((h << 5) - h + s.charCodeAt(i)) | 0;
    return 'cb-' + Math.abs(h).toString(36);
  }

  function imageContentId(img, textHint = '') {
    const srcKey = img?.currentSrc || img?.src || '';
    const altKey = (img?.alt || img?.title || '').trim();
    const hint = (textHint || '').trim();
    return contentHash(`img:${srcKey}|${altKey}|${hint}`.slice(0, 600));
  }

  function videoContentId(video, textHint = '') {
    const srcKey = video?.currentSrc || video?.src || '';
    const poster = video?.poster || '';
    const hint = (textHint || '').trim();
    return contentHash(`vid:${srcKey}|${poster}|${hint}`.slice(0, 700));
  }

  const VIOLENCE_CONTEXT_PATTERN = /\b(gun|shoot(?:ing|er)?|blood|gore|dead|death|killed|murder|stab(?:bing)?|behead(?:ed|ing)?|violence|massacre|execution)\b/i;

  function getImageContextText(img) {
    try {
      const nearbyArticle = img.closest?.('article');
      if (nearbyArticle) {
        return (nearbyArticle.textContent || '').trim().slice(0, 600);
      }
      const parent = img.closest?.('[role="article"], [data-testid="tweet"], div');
      return (parent?.textContent || '').trim().slice(0, 600);
    } catch (e) {
      return '';
    }
  }

  function getMediaContextText(node) {
    try {
      const nearbyArticle = node.closest?.('article,[role="article"],[data-testid="tweet"]');
      if (nearbyArticle) return (nearbyArticle.textContent || '').trim().slice(0, 700);
      const fallback = node.closest?.('div');
      return (fallback?.textContent || '').trim().slice(0, 700);
    } catch (e) {
      return '';
    }
  }

  function hasViolenceContextForImage(img) {
    const host = getHost();
    const localText = `${img?.alt || ''} ${img?.title || ''} ${getImageContextText(img)}`.trim();
    if (VIOLENCE_CONTEXT_PATTERN.test(localText)) return true;

    if (host.includes('twitter.com') || host.includes('x.com')) {
      try {
        // Only use query-driven context in explicit search pages, not home timeline.
        if (!window.location.pathname?.startsWith('/search')) return false;
        const q = new URLSearchParams(window.location.search).get('q') || '';
        if (q && VIOLENCE_CONTEXT_PATTERN.test(decodeURIComponent(q))) return true;
      } catch (e) {}
    }
    return false;
  }

  function isTwitterXHost() {
    const h = getHost();
    return h.includes('twitter.com') || h.includes('x.com');
  }

  /** X/Twitter line-clamp + overflow:hidden clip our overlay and hide Reveal. */
  function relaxTweetTextClipping(tweetTextEl) {
    if (!tweetTextEl?.style) return;
    try {
      tweetTextEl.style.setProperty('-webkit-line-clamp', 'unset', 'important');
      tweetTextEl.style.setProperty('line-clamp', 'unset', 'important');
      tweetTextEl.style.setProperty('max-height', 'none', 'important');
      tweetTextEl.style.setProperty('overflow', 'visible', 'important');
      const disp = getComputedStyle(tweetTextEl).display;
      if (disp === '-webkit-box' || (disp && disp.includes('flex'))) {
        tweetTextEl.style.setProperty('display', 'block', 'important');
      }
    } catch (e) {}
  }

  function resolveTweetTextElement(target, el) {
    return (
      (target.matches?.('[data-testid="tweetText"]') && target) ||
      target.querySelector?.('[data-testid="tweetText"]') ||
      el.closest?.('[data-testid="tweetText"]')
    );
  }

  /** Unclip shield overlays inside tweet/media cells (limited depth). */
  function relaxTwitterOverflowAncestors(fromEl, maxHops = 6) {
    if (!isTwitterXHost() || !fromEl) return;
    const article = fromEl.closest?.('article');
    let n = fromEl.parentElement;
    let hops = 0;
    while (n && article?.contains(n) && hops < maxHops) {
      try {
        const st = getComputedStyle(n);
        if (st.overflow === 'hidden' || st.overflowX === 'hidden' || st.overflowY === 'hidden') {
          n.style.setProperty('overflow', 'visible', 'important');
        }
      } catch (e) {}
      n = n.parentElement;
      hops++;
    }
  }

  /** True if this node still has a functional text block overlay (X may drop our DOM on re-render). */
  function textShieldIntactForElement(el) {
    const root =
      el.closest?.('.cb-shield-blocked') || (el.classList?.contains(BLOCKED_CLASS) ? el : null);
    return !!(root && root.querySelector?.('.cb-shield-overlay'));
  }

  function stripBrokenTextShield(target) {
    if (!target || target.nodeType !== Node.ELEMENT_NODE) return;
    try {
      target.querySelectorAll?.('.cb-shield-overlay').forEach((n) => n.remove());
      target.classList.remove(BLOCKED_CLASS, 'cb-shield-revealed');
      delete target.dataset.cbContentId;
      delete target.dataset.originalContent;
      [...target.querySelectorAll('.cb-shield-block-wrapper')].forEach((w) => {
        const p = w.parentNode;
        if (!p) return;
        while (w.firstChild) p.insertBefore(w.firstChild, w);
        w.remove();
      });
      target.style.position = '';
      target.style.display = '';
      target.style.minWidth = '';
      target.style.width = '';
    } catch (e) {}
  }

  function imageShieldIntact(img) {
    const w = img?.closest?.('.cb-shield-img-wrapper');
    return !!(w && w.querySelector?.('.cb-shield-overlay'));
  }

  function disconnectMediaWrapperSizeObserver(wrapper) {
    const meta = mediaWrapperSizeObservers.get(wrapper);
    if (!meta?.ro) return;
    try {
      meta.ro.disconnect();
    } catch (e) {}
    mediaWrapperSizeObservers.delete(wrapper);
  }

  function bindMediaWrapperSize(wrapper, el) {
    if (!wrapper || !el) return;
    const apply = () => {
      try {
        const br = el.getBoundingClientRect();
        let w = Math.ceil(br.width);
        let h = Math.ceil(br.height);
        if (w < 2 || h < 2) {
          w = Math.max(w, el.offsetWidth || 0);
          h = Math.max(h, el.offsetHeight || 0);
        }
        if (w < 2 || h < 2) return;
        wrapper.style.width = `${w}px`;
        wrapper.style.height = `${h}px`;
        wrapper.style.boxSizing = 'border-box';
      } catch (e) {}
    };
    disconnectMediaWrapperSizeObserver(wrapper);
    apply();
    try {
      const ro = new ResizeObserver(() => apply());
      ro.observe(el);
      mediaWrapperSizeObservers.set(wrapper, { ro, el });
    } catch (e) {}
    if (el.tagName === 'IMG') {
      if (!el.complete) el.addEventListener('load', apply, { once: true });
    } else if (el.tagName === 'VIDEO') {
      el.addEventListener('loadedmetadata', apply, { once: true });
    }
    requestAnimationFrame(() => {
      apply();
      requestAnimationFrame(apply);
    });
  }

  function stripBrokenImageWrapper(img) {
    const w = img?.closest?.('.cb-shield-img-wrapper');
    if (!w?.parentNode || !img) return;
    try {
      disconnectMediaWrapperSizeObserver(w);
      w.parentNode.insertBefore(img, w);
      w.remove();
    } catch (e) {}
  }

  function findOverlayByBlockId(blockId) {
    const want = String(blockId);
    for (const o of document.querySelectorAll('.cb-shield-overlay')) {
      if (o.dataset.blockId === want) return o;
    }
    return null;
  }

  /** Stacked overlays (e.g. double blockImage) produce duplicate Reveal buttons. */
  function dedupeMediaShieldOverlays(mediaWrapper) {
    if (!mediaWrapper) return;
    try {
      const overlays = mediaWrapper.querySelectorAll(':scope > .cb-shield-overlay');
      for (let i = 1; i < overlays.length; i++) overlays[i].remove();
    } catch (e) {}
  }

  function revealContent(id) {
    try {
      if (isExtensionValid()) chrome.runtime.sendMessage({ action: 'addToRevealList', id });
    } catch (e) {}
    const overlay = findOverlayByBlockId(id);
    const el = overlay?.closest?.('.cb-shield-blocked') || document.getElementById(id);
    try {
      blockedImageIds.delete(String(id));
      blockedVideoIds.delete(String(id));
      blockedTextContentIds.delete(String(id));
      syncPersistedBlockedMediaIds();
      syncPersistedBlockedTextIds();
    } catch (e) {}
    if (el?.dataset?.originalText) {
      el.replaceWith(document.createTextNode(el.dataset.originalText));
    } else if (overlay && el) {
      overlay.remove();
      el.classList.add('cb-shield-revealed');
    }
    const wrapper = el?.closest?.('.cb-shield-img-wrapper, .cb-shield-video-wrapper');
    if (wrapper) wrapper.classList.remove(BLOCKED_CLASS);
  }

  /** User-facing copy only — internal `type` kept on dataset for debugging. */
  function blockHeadlineForType(type) {
    const t = String(type || 'text');
    if (/video/i.test(t)) return 'Potentially harmful video detected.';
    if (/image/i.test(t)) return 'Potentially harmful image detected.';
    return 'Potentially harmful content detected.';
  }

  function createBlockOverlay(originalContent, id, type = 'text') {
    const overlay = document.createElement('div');
    overlay.className = 'cb-shield-overlay';
    const headline = blockHeadlineForType(type);
    overlay.innerHTML = `
      <div class="cb-shield-overlay-inner">
        <div class="cb-shield-message">
          <span class="cb-shield-icon">🛡️</span>
          <p>${headline}</p>
          <p class="cb-shield-hint">This content has been blocked to protect you.</p>
        </div>
        <div class="cb-shield-overlay-actions">
          <button type="button" class="cb-shield-reveal-btn" data-id="${id}">Reveal Content</button>
        </div>
      </div>
    `;
    overlay.dataset.originalContent = originalContent;
    overlay.dataset.blockId = id;
    overlay.dataset.detectSource = String(type);
    overlay.querySelector('.cb-shield-reveal-btn').addEventListener('click', (e) => {
      e.stopPropagation();
      revealContent(id);
    });
    return overlay;
  }

  async function blockTextNode(textNode) {
    const text = textNode.textContent.trim();
    if (text.length < 10) return false;

    const contentId = contentHash(text);
    if (await isRevealed(contentId)) return false;
    
    const { isBullying } = await analyzeTextSmart(text);
    if (!isBullying) return false;

    const span = document.createElement('span');
    span.id = contentId;
    span.className = BLOCKED_CLASS;
    span.dataset.originalText = text;
    const overlay = createBlockOverlay(text.substring(0, 200) + (text.length > 200 ? '...' : ''), contentId, 'text');
    span.appendChild(overlay);
    span.appendChild(document.createTextNode('[Content blocked]'));
    
    const parent = textNode.parentNode;
    if (parent && parent.nodeType === Node.ELEMENT_NODE) {
      parent.replaceChild(span, textNode);
      registerBlockedTextContentId(contentId);
      return true;
    }
    return false;
  }

  function isLeafTextElement(el) {
    const text = (el.textContent || '').trim();
    if (text.length < 10 || text.length > 400) return false;
    const tag = el.tagName?.toLowerCase();
    if (tag === 'div' || tag === 'article') return false;
    const textChildCount = [...(el.children || [])].filter(c => (c.textContent || '').trim().length >= 15).length;
    return textChildCount <= 2;
  }

  function registerBlockedTextContentId(contentId) {
    blockedTextContentIds.add(String(contentId));
    syncPersistedBlockedTextIds();
  }

  function resolveTextBlockTarget(el, host) {
    let target = el;
    if (host.includes('web.whatsapp.com')) {
      if (el.closest?.('#pane-side')) {
        target = el.closest?.('div._ak8j') || el.closest?.('div[role="listitem"]') || el;
      } else {
        target =
          el.closest?.('[data-testid="conversation-message-body"]') ||
          el.closest?.('span.selectable-text') ||
          el.closest?.('span[data-lexical-text="true"]') ||
          el;
      }
    } else if (host.includes('instagram.com')) {
      const bubble = el.closest?.('[data-id]') || el.closest?.('[role="listitem"]') || el.closest?.('div[class*="message"]');
      if (bubble && bubble !== el && (bubble.textContent || '').trim().length <= 600) {
        target = bubble;
      }
    }
    return target;
  }

  function mountTextBlockOverlay(target, el, text, contentId) {
    const host = getHost();
    if (target.querySelector?.('.cb-shield-overlay')) return;
    if (
      (target.classList?.contains(BLOCKED_CLASS) || target.dataset?.cbContentId === contentId) &&
      !target.querySelector?.('.cb-shield-overlay')
    ) {
      stripBrokenTextShield(target);
    }

    if (isTwitterXHost()) {
      const ttEl = resolveTweetTextElement(target, el);
      if (ttEl) {
        relaxTweetTextClipping(ttEl);
        relaxTwitterOverflowAncestors(ttEl, 6);
      }
    }

    const id = contentId;
    target.id = target.id || id;
    target.dataset.cbContentId = contentId;
    target.classList.add(BLOCKED_CLASS);
    target.dataset.originalContent = text;
    const overlay = createBlockOverlay(text.substring(0, 300) + (text.length > 300 ? '...' : ''), id, 'text');
    target.style.position = 'relative';
    target.style.display = 'inline-block';
    target.style.minWidth = '100%';
    target.style.width = '100%';
    const wrapper = document.createElement('div');
    wrapper.className = 'cb-shield-block-wrapper';
    wrapper.style.position = 'relative';
    while (target.firstChild) wrapper.appendChild(target.firstChild);
    target.appendChild(overlay);
    target.insertBefore(wrapper, overlay);
  }

  async function processTextElement(el, skipLeafCheck = false) {
    if (el.classList?.contains('cb-shield-revealed')) return;

    const shieldRoot =
      el.closest?.('.cb-shield-blocked') || (el.classList?.contains(BLOCKED_CLASS) ? el : null);
    if (
      shieldRoot &&
      shieldRoot.querySelector?.('.cb-shield-overlay') &&
      !shieldRoot.classList.contains('cb-shield-revealed')
    ) {
      return;
    }

    if (el.querySelector?.('.cb-shield-overlay')) return;

    const text = el.textContent || '';
    if (text.length < 10 || text.length > 500) return;
    if (!skipLeafCheck && !isLeafTextElement(el)) return;

    const contentId = contentHash(text);
    const host = getHost();
    if (!host.includes('web.whatsapp.com')) {
      if (await isRevealed(contentId)) return;
    }

    if (!host.includes('web.whatsapp.com') && blockedTextContentIds.has(contentId)) {
      if (textShieldIntactForElement(el)) return;
      const target = resolveTextBlockTarget(el, host);
      mountTextBlockOverlay(target, el, text, contentId);
      return;
    }

    const checkedAt = Number(el.dataset?.cbCheckedAt || 0);
    const ttlOk =
      el.dataset?.cbLastHash === contentId &&
      checkedAt &&
      Date.now() - checkedAt < NODE_RECHECK_TTL_MS;
    if (ttlOk && textShieldIntactForElement(el)) return;
    const baseResult = await analyzeTextSmart(text);
    el.dataset.cbLastHash = contentId;
    el.dataset.cbCheckedAt = String(Date.now());
    let isBullying = !!baseResult?.isBullying;
    if (!isBullying) {
      const conf = Number(baseResult?.confidence || 0);
      const isUncertain = conf >= 0.35 && conf <= 0.65;
      if (isUncertain) {
        const contextText = getMediaContextText(el);
        if (contextText && contextText.length >= 20) {
          const expanded = `${text}\n\nContext:\n${contextText}`;
          const secondPass = await analyzeTextSmart(expanded, contextText);
          isBullying = !!secondPass?.isBullying;
        }
      }
    }
    if (!isBullying) return;

    const target = resolveTextBlockTarget(el, host);
    if (target.querySelector?.('.cb-shield-overlay')) return;
    mountTextBlockOverlay(target, el, text, contentId);
    registerBlockedTextContentId(contentId);
  }

  async function processImage(img) {
    if (isTwitterProfileAvatarImage(img)) {
      try {
        const wrapper = img.closest?.('.cb-shield-img-wrapper');
        if (wrapper?.parentNode) {
          disconnectMediaWrapperSizeObserver(wrapper);
          wrapper.parentNode.insertBefore(img, wrapper);
          wrapper.remove();
        }
        img.classList.remove(BLOCKED_CLASS);
        const hint = (img.alt || img.title || '').trim();
        blockedImageIds.delete(imageContentId(img, hint));
        syncPersistedBlockedMediaIds();
      } catch (e) {}
      img.dataset.cbScanned = 'true';
      img.dataset.cbSkipAvatar = 'true';
      img.dataset.cbRetryAt = String(Date.now() + 86400000);
      return;
    }
    if (isTwitterNativeVideoCardImage(img)) {
      try {
        const wrapper = img.closest?.('.cb-shield-img-wrapper');
        if (wrapper?.parentNode) {
          disconnectMediaWrapperSizeObserver(wrapper);
          wrapper.parentNode.insertBefore(img, wrapper);
          wrapper.remove();
        }
        img.classList.remove(BLOCKED_CLASS);
        const hint = (img.alt || img.title || '').trim();
        blockedImageIds.delete(imageContentId(img, hint));
        syncPersistedBlockedMediaIds();
      } catch (e) {}
      img.dataset.cbScanned = 'true';
      img.dataset.cbSkipVideoCard = '1';
      img.dataset.cbRetryAt = String(Date.now() + 86400000);
      return;
    }
    let textToCheck = (img.alt || img.title || '').trim();
    const imgId = imageContentId(img, textToCheck);
    const imgShieldOk = imageShieldIntact(img);

    if (img.classList?.contains(BLOCKED_CLASS) && imgShieldOk) return;
    if (img.closest?.('.cb-shield-img-wrapper') && !imgShieldOk) {
      stripBrokenImageWrapper(img);
    }
    if (img.classList?.contains(BLOCKED_CLASS) && !imgShieldOk) {
      img.classList.remove(BLOCKED_CLASS);
    }

    const now = Date.now();
    const nextRetryAt = Number(img.dataset.cbRetryAt || 0);
    if (img.dataset.cbScanned === 'true' && now < nextRetryAt && !blockedImageIds.has(imgId)) return;

    if (await isRevealed(imgId)) {
      img.dataset.cbScanned = 'true';
      return;
    }
    if (blockedImageIds.has(imgId)) {
      if (!img.classList?.contains(BLOCKED_CLASS)) {
        blockImage(img, 'Previously blocked image', 'image-model', imgId);
      }
      return;
    }
    
    // Check alt/title first
    if (textToCheck.length >= 3) {
      const { isBullying } = await analyzeTextSmart(textToCheck);
      if (isBullying) {
        blockImage(img, textToCheck, 'image-alt', imgId);
        return;
      }
    }

    // Fallback for platforms where media alt text is weak (e.g. X/Twitter):
    // if nearby context clearly indicates violent content, block proactively.
    if (hasViolenceContextForImage(img)) {
      blockImage(img, 'High-risk violent image context detected', 'image-context', imgId);
      return;
    }

    // Image model check (preferred over OCR). X/Twitter often uses blob: or https URLs.
    try {
      const src = (img.currentSrc || img.src || '').trim();
      const canReadPixels =
        img.complete &&
        img.naturalWidth > 0 &&
        img.naturalHeight > 0 &&
        (src.startsWith('http') || src.startsWith('blob:') || src.startsWith('data:'));
      if (canReadPixels) {
        if (!consumeBackendBudget(1)) {
          img.dataset.cbRetryAt = String(Date.now() + 20000);
          return;
        }
        const imageBase64 = await extractImageDataUrl(img);
        const imageResult = await analyzeImageModel(imageBase64, img.currentSrc || img.src, 'image', getMediaContextText(img));
        if (imageResult?.isBullying) {
          blockImage(img, 'Image classified as bullying', 'image-model', imgId);
          return;
        }
        if (imageResult?.source === 'image-model-error' || imageResult?.source === 'no-backend') {
          // Temporary failure: retry later instead of permanently skipping.
          img.dataset.cbRetryAt = String(Date.now() + 30000);
          return;
        }
      } else if (img.complete && img.naturalWidth > 0 && img.naturalHeight > 0) {
        // Not analyzable yet (e.g. lazy src) — retry, do not mark scanned.
        img.dataset.cbRetryAt = String(Date.now() + 8000);
        return;
      }
    } catch (e) {
      console.debug('[Cyberbullying Shield] Image model skipped:', e.message);
    }
    img.dataset.cbScanned = 'true';
    img.dataset.cbRetryAt = String(Date.now() + 120000);
  }

  async function runOCR(img) {
    if (typeof Tesseract === 'undefined') {
      try {
        await loadTesseract();
      } catch (e) {
        return null;
      }
    }
    const result = await Tesseract.recognize(img, 'eng', {
      logger: () => {}
    });
    return result?.data?.text?.trim() || null;
  }

  function loadTesseract() {
    return Promise.reject(new Error('OCR not bundled'));
  }

  function blockImage(img, detectedText, type, idOverride) {
    if (!img?.parentNode) return;
    const wrapExisting = img.closest?.('.cb-shield-img-wrapper');
    if (wrapExisting?.querySelector?.('.cb-shield-overlay')) {
      dedupeMediaShieldOverlays(wrapExisting);
      return;
    }
    img.dataset.cbScanned = 'true';
    const id = idOverride || imageContentId(img, detectedText || '');
    blockedImageIds.add(id);
    syncPersistedBlockedMediaIds();
    img.id = img.id || id;
    img.classList.add(BLOCKED_CLASS);

    const wrapper = document.createElement('div');
    wrapper.className = 'cb-shield-img-wrapper';
    wrapper.style.position = 'relative';
    wrapper.style.display = 'inline-block';

    const overlay = createBlockOverlay(detectedText?.substring(0, 150) || 'Image content', img.id, type);

    img.parentNode.insertBefore(wrapper, img);
    wrapper.appendChild(img);
    wrapper.appendChild(overlay);
    dedupeMediaShieldOverlays(wrapper);
    bindMediaWrapperSize(wrapper, img);
    if (isTwitterXHost()) relaxTwitterOverflowAncestors(wrapper, 8);
    requestAnimationFrame(() => {
      try {
        const r = wrapper.getBoundingClientRect();
        if (r.height > 0 && r.height < 220) overlay.classList.add('cb-shield-overlay--compact');
      } catch (e) {}
    });
  }

  async function extractVideoFrameDataUrl(video) {
    try {
      if (!video || video.readyState < 2 || video.videoWidth <= 0 || video.videoHeight <= 0) return null;
      const maxSide = 224;
      const scale = Math.min(1, maxSide / Math.max(video.videoWidth, video.videoHeight));
      const w = Math.max(1, Math.round(video.videoWidth * scale));
      const h = Math.max(1, Math.round(video.videoHeight * scale));
      const canvas = document.createElement('canvas');
      canvas.width = w;
      canvas.height = h;
      const ctx = canvas.getContext('2d', { willReadFrequently: true });
      if (!ctx) return null;
      ctx.drawImage(video, 0, 0, w, h);
      return canvas.toDataURL('image/jpeg', 0.85);
    } catch (e) {
      return null;
    }
  }

  function blockVideo(video, detectedText, type, idOverride) {
    if (!video?.parentNode) return;
    const wrapExisting = video.closest?.('.cb-shield-video-wrapper');
    if (wrapExisting?.querySelector?.('.cb-shield-overlay')) {
      dedupeMediaShieldOverlays(wrapExisting);
      return;
    }
    const id = idOverride || videoContentId(video, detectedText || '');
    blockedVideoIds.add(id);
    syncPersistedBlockedMediaIds();
    video.id = video.id || id;
    video.classList.add(BLOCKED_CLASS);

    const wrapper = document.createElement('div');
    wrapper.className = 'cb-shield-video-wrapper';
    wrapper.style.position = 'relative';
    wrapper.style.display = 'inline-block';

    const overlay = createBlockOverlay(detectedText?.substring(0, 150) || 'Video content', video.id, type);
    video.parentNode.insertBefore(wrapper, video);
    wrapper.appendChild(video);
    wrapper.appendChild(overlay);
    dedupeMediaShieldOverlays(wrapper);
    bindMediaWrapperSize(wrapper, video);
    if (isTwitterXHost()) relaxTwitterOverflowAncestors(wrapper, 8);
    requestAnimationFrame(() => {
      try {
        const r = wrapper.getBoundingClientRect();
        if (r.height > 0 && r.height < 260) overlay.classList.add('cb-shield-overlay--compact');
      } catch (e) {}
    });
  }

  function scheduleVideoDecodeRetry(video) {
    if (!video || video.dataset.cbDecodeKick === '1') return;
    video.dataset.cbDecodeKick = '1';
    const kick = () => {
      video.dataset.cbDecodeKick = '';
      processVideo(video).catch(() => {});
    };
    video.addEventListener('loadeddata', kick, { once: true });
  }

  async function processVideo(video) {
    if (!video) return;

    const vidWrap = video.closest?.('.cb-shield-video-wrapper');
    const vShieldOk = !!(vidWrap?.querySelector?.('.cb-shield-overlay'));
    if (video.classList?.contains(BLOCKED_CLASS) && vShieldOk) return;
    if (vidWrap && !vShieldOk) {
      try {
        disconnectMediaWrapperSizeObserver(vidWrap);
        vidWrap.parentNode?.insertBefore(video, vidWrap);
        vidWrap.remove();
      } catch (e) {}
      video.classList.remove(BLOCKED_CLASS);
    } else if (video.classList?.contains(BLOCKED_CLASS) && !vShieldOk) {
      video.classList.remove(BLOCKED_CLASS);
    }

    if (!isElementProbablyVisible(video)) return;
    // Only skip when overlay is already visible — old "in wrapper" check blocked re-analysis forever
    if (video.closest?.('.cb-shield-video-wrapper')?.querySelector?.('.cb-shield-overlay')) return;

    const ctxText = getMediaContextText(video);
    const vidId = videoContentId(video, ctxText.slice(0, 120));
    if (await isRevealed(vidId)) return;
    if (blockedVideoIds.has(vidId)) {
      blockVideo(video, 'Previously blocked video', 'video-model', vidId);
      return;
    }

    const now = Date.now();
    const state = videoAnalysisState.get(vidId) || { samples: 0, positives: 0, highHit: false, nextAt: 0 };
    if (now < Number(state.nextAt || 0)) return;
    if (state.samples >= 5) return;

    if (!consumeBackendBudget(1)) {
      state.nextAt = now + 20000;
      videoAnalysisState.set(vidId, state);
      return;
    }

    const frame = await extractVideoFrameDataUrl(video);
    if (!frame) {
      state.nextAt = now + 4000;
      videoAnalysisState.set(vidId, state);
      scheduleVideoDecodeRetry(video);
      return;
    }

    const result = await analyzeImageModel(frame, video.currentSrc || video.src || null, 'video-frame', ctxText);
    state.samples += 1;
    const conf = Number(result?.confidence || 0);
    if (result?.isBullying) {
      state.positives += 1;
      if (conf >= 0.9) state.highHit = true;
    }
    state.nextAt = now + 2000;
    videoAnalysisState.set(vidId, state);

    // One positive frame is enough — server threshold already applied; avoids "never blocks" until 2 samples
    const shouldBlock = state.highHit || state.positives >= 1;
    if (shouldBlock) {
      blockVideo(video, 'Video frames classified as bullying', 'video-model', vidId);
    }
  }

  function scanNode(node) {
    if (node.nodeType === Node.TEXT_NODE) {
      const t = node.textContent?.trim();
      if (t && t.length >= 10) {
        blockTextNode(node).catch(() => {});
      }
      return;
    }
    if (node.nodeType !== Node.ELEMENT_NODE) return;

    const tag = node.tagName?.toLowerCase();
    if (tag === 'script' || tag === 'style' || tag === 'noscript') return;
    if (node.classList?.contains(BLOCKED_CLASS)) return;

    // Text in common social/comment elements
    const textContainers = ['p', 'span', 'div', 'li', 'td', 'article', 'blockquote', 
      'h1', 'h2', 'h3', 'h4', '[data-ad-comet-preview-text]', '[role="article"]',
      '.status-attachment', '.tweet-text', '.comment-body', '.post-content', 
      '.userContent', '.message-body', '[data-testid="tweetText"]'];
    
    const isTextContainer = textContainers.some(sel => {
      try {
        return typeof sel === 'string' && (sel.startsWith('[') || sel.startsWith('.') 
          ? node.matches?.(sel) 
          : tag === sel);
      } catch { return false; }
    });

    if (tag === 'img' && node.src) {
      processImage(node).catch(() => {});
      return;
    }

    if (isTextContainer || node.childNodes?.length <= 2) {
      const directText = [...(node.childNodes || [])]
        .filter(n => n.nodeType === Node.TEXT_NODE)
        .map(n => n.textContent)
        .join(' ')
        .trim();
      if (directText.length >= 15) {
        processTextElement(node).catch(() => {});
        return;
      }
    }

    for (const child of node.childNodes || []) {
      scanNode(child);
    }
  }

  const PLATFORM_SELECTORS = {
    twitter: ['[data-testid="tweetText"]'],
    instagram: [
      'span._aacl', '[data-ad-comet-preview-text="comment"]',
      'ul[role="list"] li span', 'div[role="dialog"] span._aacl'
    ].filter(Boolean),
    youtube: [
      'yt-formatted-string#content-text',
      '#content-text.ytd-comment-renderer',
      'ytd-comment-renderer yt-formatted-string.style-scope'
    ],
    whatsapp: [
      'span.selectable-text', 'span[data-lexical-text="true"]',
      '.copyable-text span', '[data-testid="conversation-message-body"] span',
      'div[data-id] span.selectable-text', 'div._ak8j',
      '#pane-side div._ak8l._ap1_ div._ak8j', '#pane-side div._ak8j'
    ]
  };

  function getHost() {
    return (window.location?.hostname || '').toLowerCase();
  }

  /** Do not block profile/avatar images on X (user still wants tweet media blocked). */
  function isTwitterProfileAvatarImage(img) {
    const h = getHost();
    if (!h.includes('twitter.com') && !h.includes('x.com')) return false;
    try {
      const src = (img.currentSrc || img.src || '').toLowerCase();
      if (src.includes('profile_images')) return true;
      const sel = [
        '[data-testid="UserAvatar-Container-unknown"]',
        '[data-testid="UserAvatar"]',
        '[data-testid="Tweet-User-Avatar"]',
        '[data-testid="UserAvatar-Container"]',
        '[data-testid="SideNav_AccountSwitcher_Button"]',
        'a[data-testid="AppTabBar_Profile_Link"]',
      ];
      for (const s of sel) {
        if (img.closest?.(s)) return true;
      }
    } catch (e) {}
    return false;
  }

  /**
   * X/Twitter: do not run image-model / alt blocking on stills inside the native video player chrome.
   * Those <img> nodes are posters/previews for the same card as <video>; video pipeline is skipped on X.
   * Uses stable data-testid wrappers only (avoids skipping quoted-tweet photos when the outer tweet has video).
   */
  function isTwitterNativeVideoCardImage(img) {
    const h = getHost();
    if (!h.includes('twitter.com') && !h.includes('x.com')) return false;
    if (!img?.closest) return false;
    try {
      const inNativeVideoUi = img.closest(
        '[data-testid="videoComponent"],[data-testid="previewInterstitial"],[data-testid="videoPlayer"]'
      );
      if (inNativeVideoUi) return true;
    } catch (e) {}
    return false;
  }

  function isWhatsAppGroupContext(el) {
    if (!getHost().includes('web.whatsapp.com')) return false;
    try {
      const listItem = el.closest?.('div[role="listitem"]');
      if (listItem) {
        if (listItem.querySelector?.('[data-icon="default-group"]')) return true;
        const listAlt = listItem.querySelector?.('img[alt]')?.getAttribute('alt') || '';
        if (listAlt.toLowerCase().includes('group')) return true;
      }
      const header = document.querySelector('header');
      if (header) {
        if (header.querySelector?.('[data-icon="default-group"]')) return true;
        const hdrAlt = header.querySelector?.('img[alt]')?.getAttribute('alt') || '';
        if (hdrAlt.toLowerCase().includes('group')) return true;
      }
    } catch (e) {}
    return false;
  }

  function getTextScanCap(host) {
    const h = host || '';
    if (
      (h.includes('twitter.com') || h.includes('x.com')) &&
      typeof window.location.pathname === 'string' &&
      window.location.pathname.startsWith('/search')
    ) {
      return MAX_TEXT_NODES_TWITTER_SEARCH;
    }
    return MAX_TEXT_NODES_PER_SCAN;
  }

  function getPlatformSelectors() {
    const h = getHost();
    if (h.includes('twitter.com') || h.includes('x.com')) return PLATFORM_SELECTORS.twitter;
    if (h.includes('instagram.com')) return PLATFORM_SELECTORS.instagram;
    if (h.includes('youtube.com') || h.includes('youtu.be')) return PLATFORM_SELECTORS.youtube;
    if (h.includes('web.whatsapp.com') || h.includes('wa.me')) return PLATFORM_SELECTORS.whatsapp;
    return null;
  }

  function registerTwitterArticlesFromNode(node) {
    if (!isTwitterXHost() || !twitterArticleObserver || !node || node.nodeType !== 1) return;
    const add = (a) => {
      if (!a || twitterArticlesObserved.has(a)) return;
      twitterArticlesObserved.add(a);
      try {
        twitterArticleObserver.observe(a);
      } catch (e) {}
    };
    try {
      if (node.matches?.('article')) add(node);
      node.querySelectorAll?.('article').forEach(add);
    } catch (e) {}
  }

  function setupTwitterFeedObservers() {
    if (!isTwitterXHost() || twitterArticleObserver) return;
    twitterArticleObserver = new IntersectionObserver(
      (entries) => {
        for (const en of entries) {
          if (!en.isIntersecting) continue;
          rescanTwitterArticle(en.target);
        }
      },
      { root: null, rootMargin: '160px 0px 200px 0px', threshold: 0 }
    );
    registerTwitterArticlesFromNode(document.body);
  }

  function rescanTwitterArticle(article) {
    if (!article?.querySelectorAll) return;
    getSettings().then(({ enabled, textDetection, imageDetection, videoDetection }) => {
      if (!enabled) return;
      const tweetTextSel = '[data-testid="tweetText"]';
      if (textDetection) {
        article.querySelectorAll(tweetTextSel).forEach((n) => {
          if (!isElementProbablyVisible(n)) return;
          processTextElement(n, true).catch(() => {});
        });
      }
      if (imageDetection) {
        article.querySelectorAll('img[src]').forEach((img) => {
          if (!isElementProbablyVisible(img)) return;
          processImage(img).catch(() => {});
        });
      }
      // Twitter/X has many autoplay/preview videos; skip video detection to avoid noise and heavy scanning.
      if (videoDetection && !isTwitterXHost()) {
        article.querySelectorAll('video').forEach((v) => {
          if (!isElementProbablyVisible(v)) return;
          processVideo(v).catch(() => {});
        });
      }
    }).catch(() => {});
  }

  async function runScan() {
    if (!isExtensionValid()) return;
    if (document.visibilityState === 'hidden') return;
    const { enabled, textDetection, imageDetection, videoDetection } = await getSettings();
    if (!enabled) return;

    const tweetTextSel = '[data-testid="tweetText"]';
    const root = document.body;
    if (!root) return;

    let textProcessed = 0;
    let imageProcessed = 0;
    let videoProcessed = 0;
    const hostLower = getHost();
    const imageCap =
      hostLower.includes('twitter.com') || hostLower.includes('x.com')
        ? MAX_IMAGE_NODES_TWITTER
        : MAX_IMAGE_NODES_PER_SCAN;
    const videoCap =
      hostLower.includes('twitter.com') || hostLower.includes('x.com')
        ? MAX_VIDEO_NODES_TWITTER
        : MAX_VIDEO_NODES_PER_SCAN;
    const textCap = getTextScanCap(hostLower);

    const processTextNodes = (nodes, maxLen = 350) => {
      nodes.forEach((n) => {
        if (textProcessed >= textCap) return;
        if (!textDetection || textShieldIntactForElement(n)) return;
        if (!isElementProbablyVisible(n)) return;
        const txt = (n.textContent || '').trim();
        if (txt.length < 10 || txt.length > maxLen) return;
        textProcessed++;
        processTextElement(n, true).catch(() => {});
      });
    };

    processTextNodes(root.querySelectorAll?.(tweetTextSel) || [], 350);

    const platformSelectors = getPlatformSelectors();
    if (platformSelectors) {
      const maxLen = 500;
      platformSelectors.forEach((sel) => {
        try {
          processTextNodes(root.querySelectorAll?.(sel) || [], maxLen);
        } catch (e) {}
      });
    }

    if (imageDetection) {
      root.querySelectorAll?.('img[src]')?.forEach((img) => {
        if (imageProcessed >= imageCap) return;
        if (!isElementProbablyVisible(img)) return;
        imageProcessed++;
        processImage(img).catch(() => {});
      });
    }

    if (videoDetection) {
      // Skip Twitter/X video detection (too noisy/heavy).
      if (hostLower.includes('twitter.com') || hostLower.includes('x.com')) {
        return;
      }
      root.querySelectorAll?.('video')?.forEach((video) => {
        if (videoProcessed >= videoCap) return;
        if (!isElementProbablyVisible(video)) return;
        videoProcessed++;
        processVideo(video).catch(() => {});
      });
    }

    const host = hostLower;
    if (host.includes('web.whatsapp.com')) return;
    if (host.includes('twitter.com') || host.includes('x.com')) return;

    const walk = (n) => {
      if (n.nodeType === Node.ELEMENT_NODE && textShieldIntactForElement(n)) return;
      if (n.tagName === 'IMG' && imageDetection) {
        if (imageProcessed >= imageCap) return;
        if (!isElementProbablyVisible(n)) return;
        imageProcessed++;
        processImage(n).catch(() => {});
      }
      else if (n.tagName === 'VIDEO' && videoDetection) {
        if (videoProcessed >= videoCap) return;
        if (!isElementProbablyVisible(n)) return;
        videoProcessed++;
        processVideo(n).catch(() => {});
      }
      else if (textDetection && n.nodeType === Node.ELEMENT_NODE) {
        if (textProcessed >= textCap) return;
        if (!isElementProbablyVisible(n)) return;
        const tag = n.tagName?.toLowerCase();
        const txt = (n.textContent || '').trim();
        const allowedTags = ['p', 'span', 'li', 'blockquote', 'td', 'h1', 'h2', 'h3', 'h4'];
        if (allowedTags.includes(tag) && txt.length >= 15 && txt.length <= 300 && !n.querySelector('.cb-shield-overlay')) {
          textProcessed++;
          processTextElement(n).catch(() => {});
          return;
        }
      }
      n.childNodes?.forEach?.(walk);
    };
    walk(root);
  }

  function init() {
    getSettings().then(({ enabled }) => {
      if (!enabled) return;

      const isTx = isTwitterXHost();
      const SCAN_INTERVAL_MS = isTx ? 2200 : 5000;
      const MUTATION_DEBOUNCE_MS = isTx ? 380 : 1200;

      setupTwitterFeedObservers();

      runScan();
      [1500, 5000].forEach((delay) => setTimeout(() => runScan(), delay));

      let scanTimeout;
      const scheduleScan = () => {
        if (document.visibilityState === 'hidden') return;
        clearTimeout(scanTimeout);
        scanTimeout = setTimeout(runScan, MUTATION_DEBOUNCE_MS);
      };

      const observer = new MutationObserver((mutations) => {
        if (!document.body) return;
        if (isTwitterXHost()) {
          for (const m of mutations) {
            m.addedNodes.forEach((n) => registerTwitterArticlesFromNode(n));
          }
        }
        getSettings().then(({ enabled: e }) => {
          if (!e) return;
          scheduleScan();
        });
      });

      observer.observe(document.body, {
        childList: true,
        subtree: true
      });

      document.addEventListener('visibilitychange', () => {
        if (document.visibilityState !== 'visible') return;
        getSettings().then(({ enabled: e }) => {
          if (!e) return;
          runScan();
          if (isTwitterXHost()) registerTwitterArticlesFromNode(document.body);
        });
      });

      setInterval(runScan, SCAN_INTERVAL_MS);
    });
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
})();
