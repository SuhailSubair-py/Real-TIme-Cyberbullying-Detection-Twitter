// Background service worker - handles storage and messaging

function normalizeBackendUrl(input) {
  let url = (input || '').trim();
  if (!url) return '';
  url = url.replace(/^http:\/\/0\.0\.0\.0(?=[:/]|$)/i, 'http://localhost');
  url = url.replace(/^https:\/\/0\.0\.0\.0(?=[:/]|$)/i, 'https://localhost');
  return url.replace(/\/+$/, '');
}

function migrateBackendUrl() {
  chrome.storage.local.get(['backendUrl'], (data) => {
    const normalized = normalizeBackendUrl(data.backendUrl || '');
    if (normalized !== (data.backendUrl || '')) {
      chrome.storage.local.set({ backendUrl: normalized });
    }
  });
}

chrome.runtime.onInstalled.addListener(() => {
  chrome.storage.local.get(['backendUrl'], (data) => {
    const normalizedUrl = normalizeBackendUrl(data.backendUrl || '');
    chrome.storage.local.set({
      enabled: true,
      textDetection: true,
      imageDetection: true,
      videoDetection: false,
      revealList: {},
      customKeywords: [],
      backendUrl: normalizedUrl,
      detectionSensitivity: 'high_recall'
    });
  });
});

chrome.runtime.onStartup.addListener(() => {
  migrateBackendUrl();
});

// Default cyberbullying keywords/patterns (can be extended)
const DEFAULT_PATTERNS = [
  /kill\s*(your)?self|kys/gi,
  /go\s*die|die\s*bitch|die\s*slut/gi,
  /you're?\s*(a\s*)?(ugly|fat|stupid|worthless|useless|pathetic|trash)\b/gi,
  /no\s*one\s*loves?\s*you|everyone\s*hates?\s*you/gi,
  /(un)?alive\s*yourself|end\s*it|rope\s*yourself/gi,
  /worthless|pathetic|subhuman|nobody\s*cares/gi,
  /ugly\s*(ass|af|as\s*fuck)/gi,
  /fat\s*(ass|pig|whale|cow)/gi,
  /stupid\s*(bitch|idiot|fool)/gi,
  /should\s*die|deserve\s*to\s*die/gi,
  /hop\s*off|jump\s*off|off\s*yourself/gi
];

const DIRECT_ATTACK_PATTERN = /\b(you|u|ur|you're|youre)\b.{0,25}\b(stupid|ugly|fat|worthless|useless|pathetic|trash|idiot|bitch|slut)\b/gi;
const THREAT_PATTERN = /\b(kill|die|hurt|stab|shoot|murder|unalive)\b.{0,20}\b(you|yourself|u)\b/gi;
const REPEATED_HARASSMENT_PATTERN = /\b(ugly|stupid|worthless|die|kys)\b/gi;

function analyzeTextRules(text) {
  if (!text || typeof text !== 'string') return { isBullying: false, matches: [] };
  const matches = [];
  const lower = text.toLowerCase();
  
  for (const pattern of DEFAULT_PATTERNS) {
    const found = text.match(pattern);
    if (found) {
      matches.push(...found);
    }
  }
  
  // Additional word-based check
  const harmfulWords = ['kys', 'unalive', 'unalive yourself', 'go die', 'you should die', 
    'worthless', 'pathetic', 'no one loves you', 'kill yourself', 'end yourself'];
  
  for (const word of harmfulWords) {
    if (lower.includes(word)) {
      const regex = new RegExp(word.replace(/\s/g, '\\s*'), 'gi');
      const m = text.match(regex);
      if (m) matches.push(...m);
    }
  }

  const directAttacks = text.match(DIRECT_ATTACK_PATTERN) || [];
  const threats = text.match(THREAT_PATTERN) || [];
  const repeated = text.match(REPEATED_HARASSMENT_PATTERN) || [];
  if (directAttacks.length) matches.push(...directAttacks);
  if (threats.length) matches.push(...threats);

  const uniqueMatches = [...new Set(matches)];
  const score = (
    uniqueMatches.length * 1.5 +
    directAttacks.length * 2.0 +
    threats.length * 2.5 +
    Math.max(0, repeated.length - 2) * 0.7
  );

  return {
    isBullying: uniqueMatches.length > 0,
    matches: uniqueMatches,
    score
  };
}

const ANALYSIS_CACHE_MAX = 500;
const analysisCache = new Map();

function cacheKey(text, contextText = '', sensitivity = 'high_recall') {
  const t = `${(text || '').trim().slice(0, 500)}|ctx:${(contextText || '').trim().slice(0, 200)}|s:${sensitivity || 'high_recall'}`;
  let h = 0;
  for (let i = 0; i < t.length; i++) h = ((h << 5) - h + t.charCodeAt(i)) | 0;
  return 'cb_' + Math.abs(h).toString(36);
}

/** Client-side fusion tuning (see DETECTION.md). Does not retrain models. */
function getSensitivityParams(mode) {
  const m = mode || 'high_recall';
  if (m === 'high_precision') {
    return {
      text: {
        modelStrong: 0.82,
        modelWeakWithSignals: 0.58,
        ruleScoreMin: 5.0,
        combinedMin: 6.5,
        ctxMinForWeakModel: 3
      },
      image: {
        vetoLowConfidence: true,
        vetoBelowProb: 0.52,
        vetoUnlessContextAtLeast: 2,
        contextOnlyBlock: 4.0
      }
    };
  }
  if (m === 'balanced') {
    return {
      text: {
        modelStrong: 0.75,
        modelWeakWithSignals: 0.5,
        ruleScoreMin: 4.0,
        combinedMin: 5.2,
        ctxMinForWeakModel: 2
      },
      image: {
        vetoLowConfidence: true,
        vetoBelowProb: 0.42,
        vetoUnlessContextAtLeast: 1,
        contextOnlyBlock: 3.5
      }
    };
  }
  return {
    text: {
      modelStrong: 0.7,
      modelWeakWithSignals: 0.45,
      ruleScoreMin: 3.2,
      combinedMin: 4.6,
      ctxMinForWeakModel: 2
    },
    // Image model is trained for high recall (~50% precision on MMHS-style test is typical).
    // Veto borderline positives when tweet/article context has no toxic signals (reduces false blocks on promos, news photos, etc.).
    image: {
      vetoLowConfidence: true,
      vetoBelowProb: 0.58,
      vetoUnlessContextAtLeast: 2,
      contextOnlyBlock: 3.0
    }
  };
}

async function analyzeWithBackend(text, backendUrl) {
  const url = backendUrl.replace(/\/$/, '') + '/predict';
  try {
    const res = await fetch(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text })
    });
    if (!res.ok) throw new Error(res.statusText);
    const data = await res.json();
    const confidence = Number(data.confidence || 0);
    return { isBullying: !!data.isBullying, confidence, matches: [], source: 'bert' };
  } catch (e) {
    return null;
  }
}

async function analyzeImageWithBackend(payload, backendUrl) {
  const url = backendUrl.replace(/\/$/, '') + '/predict-image';
  try {
    const res = await fetch(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload || {})
    });
    if (!res.ok) throw new Error(res.statusText);
    const data = await res.json();
    const confidence = Number(data.confidence || 0);
    return { isBullying: !!data.isBullying, confidence, source: data.source || 'image-model' };
  } catch (e) {
    return null;
  }
}

function contextRiskScore(contextText) {
  const text = (contextText || '').toString().toLowerCase().slice(0, 800);
  if (!text) return 0;
  let score = 0;
  if (/\b(kys|kill yourself|go die|you should die|end yourself)\b/.test(text)) score += 4;
  if (/\b(you are|you're|youre)\b/.test(text) && /\b(stupid|ugly|fat|worthless|trash|pathetic)\b/.test(text)) score += 2;
  if (/\b(hate you|nobody likes you|no one loves you)\b/.test(text)) score += 2;
  // Hateful-meme / identity-based hostility (often no explicit violence words)
  if (/\b(hateful|racist|sexist|homophobic|transphobic|nazi|bigot|antisemit|islamophob|white suprem|kkk)\b/.test(text)) {
    score += 2;
  }
  return score;
}

function fuseTextDecision(backendResult, ruleResult, contextScore = 0, textParams = null) {
  const p = textParams || getSensitivityParams('high_recall').text;
  const confidence = Number(backendResult?.confidence || 0);
  const modelPositive = !!backendResult?.isBullying;
  const ruleScore = Number(ruleResult?.score || 0);
  const rulePositive = !!ruleResult?.isBullying;
  const combinedScore = ruleScore + contextScore + (modelPositive ? confidence * 4 : 0);

  const isBullying =
    (modelPositive && confidence >= p.modelStrong) ||
    (modelPositive &&
      (rulePositive || contextScore >= p.ctxMinForWeakModel) &&
      confidence >= p.modelWeakWithSignals) ||
    ruleScore >= p.ruleScoreMin ||
    combinedScore >= p.combinedMin;

  return {
    isBullying,
    confidence,
    combinedScore,
    ruleScore,
    contextScore,
    matches: ruleResult?.matches || [],
    source: modelPositive ? 'bert+rules' : 'rules+context'
  };
}

function fuseImageDecision(backendResult, contextScore = 0, imageParams = null) {
  const p = imageParams || getSensitivityParams('high_recall').image;
  const confidence = Number(backendResult?.confidence || 0);
  const modelPositive = !!backendResult?.isBullying;
  if (modelPositive) {
    let allow = true;
    if (p.vetoLowConfidence && confidence < p.vetoBelowProb && contextScore < p.vetoUnlessContextAtLeast) {
      allow = false;
    }
    return {
      isBullying: allow,
      confidence,
      contextScore,
      weightedScore: confidence * 5 + contextScore,
      source: allow ? (backendResult?.source || 'image-model') : 'image-model-veto'
    };
  }
  const weightedScore = contextScore;
  const isBullying = contextScore >= p.contextOnlyBlock;
  return {
    isBullying,
    confidence,
    contextScore,
    weightedScore,
    source: backendResult?.source || 'image-model'
  };
}

function bytesToBase64(bytes) {
  let binary = '';
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) {
    const sub = bytes.subarray(i, i + chunk);
    binary += String.fromCharCode.apply(null, sub);
  }
  return btoa(binary);
}

async function fetchImageAsDataUrl(imageUrl) {
  try {
    const res = await fetch(imageUrl, {
      method: 'GET',
      mode: 'cors',
      credentials: 'omit',
      cache: 'no-store',
    });
    if (!res.ok) return null;
    const buf = await res.arrayBuffer();
    const bytes = new Uint8Array(buf);
    const ct = (res.headers.get('content-type') || 'image/jpeg').split(';')[0];
    return `data:${ct};base64,${bytesToBase64(bytes)}`;
  } catch (e) {
    return null;
  }
}

chrome.runtime.onMessage.addListener((request, sender, sendResponse) => {
  if (request.action === 'analyzeText') {
    const text = request.text;
    const contextText = request.contextText || '';
    chrome.storage.local.get({ backendUrl: '', detectionSensitivity: 'high_recall' }, (data) => {
      const sensitivity = data.detectionSensitivity || 'high_recall';
      const key = cacheKey(text, contextText, sensitivity);
      const cached = analysisCache.get(key);
      if (cached !== undefined) {
        sendResponse(cached);
        return;
      }
      const textParams = getSensitivityParams(sensitivity).text;
      const run = async () => {
        const url = normalizeBackendUrl(data.backendUrl || '');
        if (url !== (data.backendUrl || '')) {
          chrome.storage.local.set({ backendUrl: url });
        }
        let result;
        const ruleResult = analyzeTextRules(text);
        const contextScore = contextRiskScore(contextText);
        if (url) {
          const backendResult = await analyzeWithBackend(text, url);
          result = backendResult
            ? fuseTextDecision(backendResult, ruleResult, contextScore, textParams)
            : {
                ...ruleResult,
                confidence: 0,
                contextScore,
                source: 'rules-only'
              };
        } else {
          result = {
            ...ruleResult,
            confidence: 0,
            contextScore,
            source: 'rules-only'
          };
        }
        if (analysisCache.size >= ANALYSIS_CACHE_MAX) {
          const first = analysisCache.keys().next().value;
          if (first) analysisCache.delete(first);
        }
        analysisCache.set(key, result);
        sendResponse(result);
      };
      run().catch(() => {
        sendResponse({ isBullying: false, matches: [], source: 'error' });
      });
    });
    return true;
  } else if (request.action === 'analyzeImage') {
    chrome.storage.local.get({ backendUrl: '', detectionSensitivity: 'high_recall' }, async (data) => {
      const url = normalizeBackendUrl(data.backendUrl || '');
      if (url !== (data.backendUrl || '')) {
        chrome.storage.local.set({ backendUrl: url });
      }
      if (!url) {
        sendResponse({ isBullying: false, source: 'no-backend' });
        return;
      }
      let imageBase64 = request.imageBase64 || null;
      const imageUrl = request.imageUrl || null;
      // If content script can't read pixels (tainted canvas), try downloading via extension.
      if (!imageBase64 && imageUrl) {
        imageBase64 = await fetchImageAsDataUrl(imageUrl);
      }
      const payload = {
        image_base64: imageBase64,
        image_url: imageBase64 ? null : imageUrl,
        media_type: request.mediaType || 'image'
      };
      const result = await analyzeImageWithBackend(payload, url);
      if (!result) {
        sendResponse({ isBullying: false, source: 'image-model-error' });
        return;
      }
      const contextScore = contextRiskScore(request.contextText || '');
      const sensitivity = data.detectionSensitivity || 'high_recall';
      const imageParams = getSensitivityParams(sensitivity).image;
      sendResponse(fuseImageDecision(result, contextScore, imageParams));
    });
    return true;
  } else if (request.action === 'addToRevealList') {
    chrome.storage.local.get('revealList', (data) => {
      const list = data.revealList || {};
      list[request.id] = true;
      chrome.storage.local.set({ revealList: list }, () => sendResponse({ ok: true }));
    });
    return true; // Async response
  } else if (request.action === 'removeFromRevealList') {
    chrome.storage.local.get('revealList', (data) => {
      const list = data.revealList || {};
      delete list[request.id];
      chrome.storage.local.set({ revealList: list }, () => sendResponse({ ok: true }));
    });
    return true;
  } else if (request.action === 'isRevealed') {
    chrome.storage.local.get('revealList', (data) => {
      const list = data.revealList || {};
      sendResponse({ revealed: !!list[request.id] });
    });
    return true;
  }
  return false;
});
