document.addEventListener('DOMContentLoaded', () => {
  const enabled = document.getElementById('enabled');
  const backendUrl = document.getElementById('backendUrl');
  const textDetection = document.getElementById('textDetection');
  const imageDetection = document.getElementById('imageDetection');
  const videoDetection = document.getElementById('videoDetection');
  const detectionSensitivity = document.getElementById('detectionSensitivity');
  const clearRevealed = document.getElementById('clearRevealed');

  const normalizeBackendUrl = (input) => {
    let url = (input || '').trim();
    if (!url) return '';
    url = url.replace(/^http:\/\/0\.0\.0\.0(?=[:/]|$)/i, 'http://localhost');
    url = url.replace(/^https:\/\/0\.0\.0\.0(?=[:/]|$)/i, 'https://localhost');
    return url.replace(/\/+$/, '');
  };

  chrome.storage.local.get(
    {
      enabled: true,
      textDetection: true,
      imageDetection: true,
      videoDetection: false,
      backendUrl: '',
      detectionSensitivity: 'high_recall'
    },
    (data) => {
      enabled.checked = data.enabled;
      textDetection.checked = data.textDetection;
      imageDetection.checked = data.imageDetection;
      if (videoDetection) videoDetection.checked = data.videoDetection === true;
      backendUrl.value = normalizeBackendUrl(data.backendUrl || '');
      const sens = data.detectionSensitivity || 'high_recall';
      if (detectionSensitivity) {
        detectionSensitivity.value = ['high_recall', 'balanced', 'high_precision'].includes(sens)
          ? sens
          : 'high_recall';
      }
    }
  );

  enabled.addEventListener('change', () => {
    chrome.storage.local.set({ enabled: enabled.checked });
  });
  backendUrl.addEventListener('blur', () => {
    const normalized = normalizeBackendUrl(backendUrl.value);
    backendUrl.value = normalized;
    chrome.storage.local.set({ backendUrl: normalized });
  });
  textDetection.addEventListener('change', () => {
    chrome.storage.local.set({ textDetection: textDetection.checked });
  });
  imageDetection.addEventListener('change', () => {
    chrome.storage.local.set({ imageDetection: imageDetection.checked });
  });

  if (videoDetection) {
    videoDetection.addEventListener('change', () => {
      chrome.storage.local.set({ videoDetection: videoDetection.checked });
    });
  }

  if (detectionSensitivity) {
    detectionSensitivity.addEventListener('change', () => {
      chrome.storage.local.set({ detectionSensitivity: detectionSensitivity.value });
    });
  }

  clearRevealed.addEventListener('click', () => {
    chrome.storage.local.set({ revealList: {} }, () => {
      clearRevealed.textContent = 'Cleared';
      setTimeout(() => {
        clearRevealed.textContent = 'Clear revealed list';
      }, 1500);
    });
  });
});
