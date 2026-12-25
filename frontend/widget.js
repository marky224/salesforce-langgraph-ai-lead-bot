// @ts-check
/**
 * widget.js — AI Sales Lead Bot for markandrewmarquez.com
 *
 * Drop this file + chat-widget.css into your site's file structure
 * and add the script tag before </body> on any page you want the
 * chat bubble to appear.
 */

// ---------------------------------------------------------------------------
// Types (JSDoc — checked by `npm run typecheck` in widget-typecheck/)
// ---------------------------------------------------------------------------

/**
 * Backend `ConversationStage` enum `.value` strings (backend/app/models/schemas.py).
 * @typedef {'greeting' | 'discovery' | 'qualification' | 'objection_handling'
 *   | 'lead_capture' | 'confirmation' | 'complete'} ConversationStage
 */

/**
 * Contact fields collected so far (backend `LeadData`); any may be missing or null.
 * @typedef {Object} LeadData
 * @property {string | null} [first_name]
 * @property {string | null} [last_name]
 * @property {string | null} [email]
 * @property {string | null} [company]
 * @property {string | null} [phone]
 * @property {string | null} [title]
 */

/**
 * One `data:` line from POST /chat/stream (server.py `event_generator`).
 * Token lines carry only `token`; an error line only `error`; the final
 * line carries `done` plus the rest.
 * @typedef {Object} SseEvent
 * @property {string} [token]
 * @property {string} [error]
 * @property {boolean} [done]
 * @property {string} [thread_id]
 * @property {LeadData} [lead_data]
 * @property {ConversationStage} [stage]
 * @property {boolean} [is_complete]
 * @property {string | null} [lead_id]
 */

/**
 * Reply from POST /chat/init (the fields the widget reads).
 * @typedef {Object} ChatInitReply
 * @property {string} thread_id
 * @property {string} greeting
 */

/**
 * @typedef {Object} Persona
 * @property {string} name
 * @property {string} avatar
 */

/**
 * @typedef {Object} WidgetConfig
 * @property {string} backendUrl
 * @property {Persona & { tagline: string }} assistant
 * @property {Persona} user
 * @property {string} cssPath
 */

/**
 * nlux streaming-adapter observer (the methods the adapter calls).
 * @typedef {Object} StreamObserver
 * @property {(chunk: string) => void} next
 * @property {(error: Error) => void} error
 * @property {() => void} complete
 */

/**
 * Whether the backend can answer. It sleeps when idle, so 'waking' is normal on a first visit.
 * @typedef {'waking' | 'online' | 'offline'} BackendStatus
 */

/**
 * @typedef {Object} StartupText
 * @property {(status: BackendStatus) => void} show
 */

/**
 * @typedef {Object} ChatWidgetApi
 * @property {() => void} init
 * @property {() => void} toggle
 * @property {() => string | null} getThreadId
 */

/**
 * `window` plus the globals the host page sets and the widget exposes.
 * @typedef {Window & typeof globalThis & {
 *   CHAT_BACKEND_URL?: string,
 *   CHAT_CSS_PATH?: string,
 *   __chatWidget: ChatWidgetApi,
 * }} WidgetWindow
 */

const widgetWindow = /** @type {WidgetWindow} */ (window);

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

/** @type {WidgetConfig} */
const CONFIG = {
  backendUrl: widgetWindow.CHAT_BACKEND_URL || 'http://localhost:8000',

  assistant: {
    name: 'TARS',
    tagline: 'AI Solutions Advisor',
    avatar: 'https://zealous-moss-0360b7210.7.azurestaticapps.net/tars-avatar.svg',
  },

  user: {
    name: 'You',
    avatar: 'https://api.dicebear.com/9.x/initials/svg?seed=You&backgroundColor=475569',
  },

  // CSS path — auto-resolved relative to this script's origin so it
  // loads from Azure Static Web Apps even when embedded on GitHub Pages
  get cssPath() {
    if (widgetWindow.CHAT_CSS_PATH) return widgetWindow.CHAT_CSS_PATH;
    try {
      const scriptUrl = new URL(import.meta.url);
      return `${scriptUrl.origin}/chat-widget.css`;
    } catch {
      return '/chat-widget.css';
    }
  },
};

// ---------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------

/** @type {string | null} */
let threadId = null;
let chatInstance = null;
let isOpen = false;
let isInitialised = false;
/**
 * In-flight mountChat(), so reopening during init doesn't start a second /chat/init.
 * @type {Promise<void> | null}
 */
let mountPromise = null;
/** @type {BackendStatus} */
let backendStatus = 'waking';
/** Goes up with every new status source, so a slow check can't overwrite a newer result. */
let statusTurn = 0;
/**
 * The startup text on screen, or null when the chat isn't loading.
 * @type {StartupText | null}
 */
let startupText = null;

// ---------------------------------------------------------------------------
// Backend status (header label + loading message)
// ---------------------------------------------------------------------------

/** @type {Record<BackendStatus, { label: string, loading: string }>} */
const STATUS_TEXT = {
  waking: { label: 'Waking', loading: `${CONFIG.assistant.name} is waking up…` },
  online: { label: 'Online', loading: `${CONFIG.assistant.name} is getting ready…` },
  offline: { label: 'Offline', loading: `${CONFIG.assistant.name} can't be reached right now.` },
};

/** @param {BackendStatus} status */
function showStatus(status) {
  backendStatus = status;
  const tagline = document.querySelector('#mm-chat-panel .mm-header-tagline');
  if (tagline) {
    tagline.textContent = `${CONFIG.assistant.tagline} · ${STATUS_TEXT[status].label}`;
  }
  const loading = document.querySelector('#mm-chat-loading .mm-loading-text');
  if (loading) loading.textContent = STATUS_TEXT[status].loading;
  if (startupText) startupText.show(status);
}

/**
 * Show a status learned from the chat itself; any check still running is ignored.
 * @param {BackendStatus} status
 */
function settleStatus(status) {
  statusTurn += 1;
  showStatus(status);
}

/** Ask the backend if it is ready. The request also wakes a sleeping backend. */
async function checkStatus() {
  statusTurn += 1;
  const turn = statusTurn;
  // An awake backend answers well within this; a slower one is starting up.
  const slowTimer = setTimeout(() => {
    if (turn === statusTurn) showStatus('waking');
  }, 1500);

  // Not AbortSignal.timeout(): browsers from before 2022 lack it and would read as offline.
  const controller = new AbortController();
  const giveUpTimer = setTimeout(() => controller.abort(), 30000);

  /** @type {BackendStatus} */
  let status = 'offline';
  try {
    const response = await fetch(`${CONFIG.backendUrl}/health/ready`, {
      cache: 'no-store',
      signal: controller.signal,
    });
    if (response.ok) status = 'online';
  } catch (err) {
    console.warn('Chat widget: backend status check failed:', err);
  }
  clearTimeout(slowTimer);
  clearTimeout(giveUpTimer);
  if (turn === statusTurn) showStatus(status);
}

// ---------------------------------------------------------------------------
// Startup text (typed above the loading message until the greeting arrives)
// ---------------------------------------------------------------------------

/** For show only: the page can't see these parts start, it just types them while it waits. */
const STARTUP_INTRO = [
  `${CONFIG.assistant.name} STARTUP`,
  'power ............ ok',
  'antennas ......... ok',
  'memory ........... ok',
];

/**
 * These follow the backend's real status. Offline names the chat, not the server: it also
 * shows when the chat library can't load while the server is up.
 * @type {Record<BackendStatus, string[]>}
 */
const STARTUP_STATUS_LINES = {
  waking: ['waking server ....'],
  online: ['server ........... online', 'writing greeting ..'],
  offline: ['chat ............. offline'],
};

/**
 * @param {HTMLElement} box
 * @returns {StartupText}
 */
function createStartupText(box) {
  const intro = [...STARTUP_INTRO];
  /** @type {number[]} */
  let timers = [];
  /** @type {BackendStatus | null} */
  let shown = null;
  /** When the newest line is fully typed, so the next one doesn't type over it. */
  let typedAt = 0;

  /**
   * @param {string} text
   * @param {number} charMs
   */
  const addLine = (text, charMs) => {
    typedAt = performance.now() + text.length * charMs;
    const line = document.createElement('div');
    line.className = 'mm-startup-line';
    const typed = document.createElement('span');
    typed.className = 'mm-startup-text';
    typed.style.setProperty('--mm-chars', String(text.length));
    typed.style.setProperty('--mm-char-ms', `${charMs}ms`);
    typed.textContent = text;
    line.append(typed);
    box.append(line);
  };

  /**
   * Type the intro lines still left, then `statusLines`.
   * @param {string[]} statusLines
   * @param {boolean} quick
   */
  const play = (statusLines, quick) => {
    timers.forEach((timer) => window.clearTimeout(timer));
    timers = [];
    let delay = Math.max(0, typedAt - performance.now());
    for (const text of intro) {
      timers.push(window.setTimeout(() => {
        intro.shift();
        addLine(text, quick ? 10 : 38);
      }, delay));
      delay += quick ? 250 : 2200;
    }
    for (const text of statusLines) {
      timers.push(window.setTimeout(() => addLine(text, 38), delay));
      delay += 1500;
    }
  };

  // No status line until this open's check answers or runs slow, or the chat fails to load.
  play([], false);

  return {
    show(status) {
      if (status === shown) return;
      shown = status;
      // Slow while the server wakes (about 12 s), quick once it has answered.
      play(STARTUP_STATUS_LINES[status], status !== 'waking');
    },
  };
}

// ---------------------------------------------------------------------------
// Custom SSE Streaming Adapter
// ---------------------------------------------------------------------------

function createCustomAdapter() {
  return {
    /**
     * @param {string} message
     * @param {StreamObserver} observer
     */
    streamText: async (message, observer) => {
      try {
        const response = await fetch(`${CONFIG.backendUrl}/chat/stream`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            message: message,
            thread_id: threadId,
          }),
        });

        if (!response.ok) {
          // A 4xx (such as the rate limit) means the backend is up.
          if (response.status >= 500) settleStatus('offline');
          observer.error(new Error(`Server returned ${response.status}`));
          return;
        }

        // Thrown into the catch below, so it is logged and reported like any stream error.
        if (!response.body) {
          throw new Error('Chat stream response has no body');
        }

        const reader = response.body.getReader();
        const decoder = new TextDecoder();
        let buffer = '';

        while (true) {
          const { done, value } = await reader.read();
          if (done) break;

          buffer += decoder.decode(value, { stream: true });
          const lines = buffer.split('\n');
          buffer = lines.pop() || '';

          for (const line of lines) {
            if (!line.startsWith('data: ')) continue;

            /** @type {SseEvent} */
            let data;
            try {
              data = JSON.parse(line.slice(6));
            } catch (parseErr) {
              console.debug('Skipping SSE line:', line);
              continue;
            }
            if (!data || typeof data !== 'object') {
              console.debug('Skipping SSE line:', line);
              continue;
            }

            if (data.token) {
              observer.next(data.token);
            }

            if (data.error) {
              settleStatus('offline');
              observer.error(new Error(data.error));
              return;
            }

            if (data.done) {
              settleStatus('online');
              if (data.thread_id) {
                threadId = data.thread_id;
              }
              // UI side-effects must not kill the stream, but must not be silent either.
              if (data.lead_data) {
                try {
                  updateLeadFieldsPanel(data.lead_data, data.stage);
                } catch (uiErr) {
                  console.error('Lead fields panel update failed:', uiErr);
                }
              }
              if (data.is_complete) {
                try {
                  handleConversationComplete(data.lead_id);
                } catch (uiErr) {
                  console.error('Conversation complete handler failed:', uiErr);
                }
              }
            }
          }
        }

        observer.complete();
      } catch (err) {
        console.error('Chat stream error:', err);
        settleStatus('offline');
        observer.error(/** @type {Error} */ (err));
      }
    },
  };
}

// ---------------------------------------------------------------------------
// Chat initialisation
// ---------------------------------------------------------------------------

async function initConversation() {
  try {
    const response = await fetch(`${CONFIG.backendUrl}/chat/init`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
    });

    if (!response.ok) {
      throw new Error(`Init failed: ${response.status}`);
    }

    /** @type {ChatInitReply} */
    const data = await response.json();
    threadId = data.thread_id;
    settleStatus('online');
    return data.greeting;
  } catch (err) {
    console.error('Failed to initialise conversation:', err);
    settleStatus('offline');
    return (
      "Hey there! I'm TARS, an AI solutions advisor working with Mark. " +
      "Whether you need help with IT automation, data engineering, " +
      "cybersecurity, or AI-powered workflows — I'd love to hear " +
      "what you're working on."
    );
  }
}

// ---------------------------------------------------------------------------
// Chat widget mount
// ---------------------------------------------------------------------------

async function mountChat() {
  // Check before the import and /chat/init (a paid LLM call), so a missing container costs nothing.
  const container = document.getElementById('mm-chat-container');
  if (!container) {
    console.error('Chat widget: #mm-chat-container not found; cannot mount chat.');
    return;
  }

  // Without this the panel is blank until /chat/init returns.
  const loading = document.createElement('div');
  loading.id = 'mm-chat-loading';
  // Screen readers get the message only, not each line as it is typed.
  loading.innerHTML = `
    <div class="mm-startup" aria-hidden="true"></div>
    <div class="mm-loading-text" role="status"></div>
  `;
  container.replaceChildren(loading);
  startupText = null;
  showStatus(backendStatus);
  // After showStatus: that status may be from page load, and a typed line can't be taken back.
  startupText = createStartupText(/** @type {HTMLElement} */ (loading.querySelector('.mm-startup')));

  const { createAiChat } = await import(
    // @ts-expect-error -- CDN ESM URL; no local type declarations for @nlux/core.
    'https://cdn.jsdelivr.net/npm/@nlux/core@2.17.1/+esm'
  );

  const greeting = await initConversation();
  const adapter = createCustomAdapter();

  chatInstance = createAiChat()
    .withAdapter(adapter)
    .withPersonaOptions({
      assistant: {
        name: CONFIG.assistant.name,
        tagline: CONFIG.assistant.tagline,
        avatar: CONFIG.assistant.avatar,
      },
      user: {
        name: CONFIG.user.name,
        avatar: CONFIG.user.avatar,
      },
    })
    .withInitialConversation([
      {
        role: 'assistant',
        message: greeting,
      },
    ])
    .withConversationOptions({
      layout: 'bubbles',
      scrollWhenGenerating: true,
    })
    .withComposerOptions({
      placeholder: 'Ask me about IT solutions...',
      autoFocus: true,
    })
    .withDisplayOptions({
      colorScheme: 'dark',
      width: '100%',
      height: '100%',
    });

  loading.remove();
  startupText = null;
  chatInstance.mount(container);
  isInitialised = true;
}

// ---------------------------------------------------------------------------
// Floating bubble UI
// ---------------------------------------------------------------------------

function toggleChat() {
  const panel = document.getElementById('mm-chat-panel');
  const bubble = document.getElementById('mm-chat-bubble');
  if (!panel || !bubble) {
    console.error('Chat widget: #mm-chat-panel or #mm-chat-bubble not found; cannot toggle chat.');
    return;
  }
  const bubbleIcon = /** @type {HTMLElement | null} */ (bubble.querySelector('.bubble-icon'));
  const closeIcon = /** @type {HTMLElement | null} */ (bubble.querySelector('.close-icon'));
  if (!bubbleIcon || !closeIcon) {
    console.error('Chat widget: bubble icons (.bubble-icon / .close-icon) not found; cannot toggle chat.');
    return;
  }

  isOpen = !isOpen;

  if (isOpen) {
    panel.classList.add('open');
    bubble.classList.add('active');
    bubbleIcon.style.display = 'none';
    closeIcon.style.display = 'block';

    // It may have gone back to sleep since the last check.
    checkStatus();

    // Cleared when settled, so a later open retries after a failed mount.
    if (!isInitialised && !mountPromise) {
      mountPromise = mountChat()
        .catch((err) => {
          console.error('Chat widget: failed to mount chat:', err);
          settleStatus('offline');
        })
        .finally(() => {
          mountPromise = null;
        });
    }
  } else {
    panel.classList.remove('open');
    bubble.classList.remove('active');
    bubbleIcon.style.display = 'block';
    closeIcon.style.display = 'none';
  }
}

// ---------------------------------------------------------------------------
// Lead fields panel — shows what contact info has been collected so far
// ---------------------------------------------------------------------------

/** @type {Set<ConversationStage>} */
const LEAD_CAPTURE_STAGES = new Set([
  'lead_capture',
  'confirmation',
  'complete',
]);

/**
 * @param {LeadData} leadData
 * @param {ConversationStage} [stage]
 */
function updateLeadFieldsPanel(leadData, stage) {
  const panel = document.getElementById('mm-lead-fields');
  if (!panel) return;

  // Show the panel once we've reached lead_capture (or later), OR whenever
  // any contact field has been captured — whichever comes first.
  const hasAnyValue =
    leadData &&
    (leadData.first_name ||
      leadData.last_name ||
      leadData.title ||
      leadData.company ||
      leadData.email ||
      leadData.phone);

  const shouldShow =
    (stage !== undefined && LEAD_CAPTURE_STAGES.has(stage)) || hasAnyValue;

  if (!shouldShow) {
    panel.style.display = 'none';
    return;
  }
  panel.style.display = 'block';

  const fullName = [leadData.first_name, leadData.last_name]
    .filter(Boolean)
    .join(' ');

  /**
   * @param {string} id
   * @param {string | null | undefined} value
   */
  const set = (id, value) => {
    const el = document.getElementById(id);
    if (!el) return;
    if (value) {
      el.textContent = value;
      el.classList.remove('empty');
    } else {
      el.textContent = '';
      el.classList.add('empty');
    }
  };

  set('mm-lf-name', fullName);
  set('mm-lf-title', leadData.title);
  set('mm-lf-company', leadData.company);
  set('mm-lf-email', leadData.email);
  set('mm-lf-phone', leadData.phone);
}

// ---------------------------------------------------------------------------
// Conversation completion handler
// ---------------------------------------------------------------------------

/** @param {string | null | undefined} leadId */
function handleConversationComplete(leadId) {
  console.info('Conversation complete. Lead ID:', leadId);

  setTimeout(() => {
    const banner = document.getElementById('mm-completion-banner');
    if (banner) {
      banner.style.display = 'flex';
    }
  }, 2000);
}

// ---------------------------------------------------------------------------
// Inject DOM elements
// ---------------------------------------------------------------------------

function injectWidget() {
  // Load nlux Nova theme CSS
  const themeLink = document.createElement('link');
  themeLink.rel = 'stylesheet';
  themeLink.href = 'https://cdn.jsdelivr.net/npm/@nlux/themes@2.17.1/nova.css';
  document.head.appendChild(themeLink);

  // Load widget styles
  const styleLink = document.createElement('link');
  styleLink.rel = 'stylesheet';
  styleLink.href = CONFIG.cssPath;
  document.head.appendChild(styleLink);

  // Create the chat panel
  const panel = document.createElement('div');
  panel.id = 'mm-chat-panel';
  panel.innerHTML = `
    <div class="mm-chat-header">
      <div class="mm-chat-header-info">
        <img src="${CONFIG.assistant.avatar}" alt="${CONFIG.assistant.name}" class="mm-header-avatar" />
        <div>
          <div class="mm-header-name">${CONFIG.assistant.name}</div>
          <div class="mm-header-tagline">${CONFIG.assistant.tagline}</div>
        </div>
      </div>
      <button class="mm-chat-minimize" onclick="window.__chatWidget.toggle()" aria-label="Minimize chat">
        <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
          <line x1="5" y1="12" x2="19" y2="12"></line>
        </svg>
      </button>
    </div>
    <div id="mm-chat-container"></div>
    <div id="mm-lead-fields" style="display:none" aria-label="Contact info collected so far">
      <div class="mm-lf-heading">Contact info</div>
      <div class="mm-lf-row"><span class="mm-lf-label">Name:</span><span id="mm-lf-name" class="mm-lf-value empty"></span></div>
      <div class="mm-lf-row"><span class="mm-lf-label">Title:</span><span id="mm-lf-title" class="mm-lf-value empty"></span></div>
      <div class="mm-lf-row"><span class="mm-lf-label">Company:</span><span id="mm-lf-company" class="mm-lf-value empty"></span></div>
      <div class="mm-lf-row"><span class="mm-lf-label">Email:</span><span id="mm-lf-email" class="mm-lf-value empty"></span></div>
      <div class="mm-lf-row"><span class="mm-lf-label">Phone:</span><span id="mm-lf-phone" class="mm-lf-value empty"></span></div>
    </div>
    <div id="mm-completion-banner" style="display:none">
      <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round">
        <polyline points="20 6 9 17 4 12"></polyline>
      </svg>
      <span>Thanks! Someone from the team will reach out soon.</span>
    </div>
  `;
  document.body.appendChild(panel);

  // Create the floating bubble
  const bubble = document.createElement('button');
  bubble.id = 'mm-chat-bubble';
  bubble.setAttribute('aria-label', 'Open chat');
  bubble.onclick = () => widgetWindow.__chatWidget.toggle();
  bubble.innerHTML = `
    <span class="bubble-icon">
      <svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
        <path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"></path>
      </svg>
    </span>
    <span class="close-icon" style="display:none">
      <svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
        <line x1="18" y1="6" x2="6" y2="18"></line>
        <line x1="6" y1="6" x2="18" y2="18"></line>
      </svg>
    </span>
  `;
  document.body.appendChild(bubble);

  // Pulse after delay
  setTimeout(() => {
    bubble.classList.add('pulse');
    setTimeout(() => bubble.classList.remove('pulse'), 3000);
  }, 5000);

  // Start waking the backend now, before the visitor opens the chat.
  checkStatus();
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

widgetWindow.__chatWidget = {
  init: injectWidget,
  toggle: toggleChat,
  getThreadId: () => threadId,
};

// Auto-initialise
if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', injectWidget);
} else {
  injectWidget();
}
