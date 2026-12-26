<template>
  <div class="home">
    <div class="home-inner">
      <header class="brand">
        <span class="brand-mark" aria-hidden="true">
          <svg viewBox="0 0 40 40" width="30" height="30">
            <g stroke="currentColor" stroke-width="2" stroke-linecap="round" opacity="0.5">
              <path d="M8 12h24M8 20h24M8 28h14" />
            </g>
            <g fill="currentColor">
              <circle cx="8" cy="12" r="3" /><circle cx="20" cy="12" r="3" /><circle cx="32" cy="12" r="3" />
              <circle cx="8" cy="20" r="3" /><circle cx="20" cy="20" r="3" /><circle cx="32" cy="20" r="3" />
              <circle cx="8" cy="28" r="3" /><circle cx="22" cy="28" r="3" />
            </g>
          </svg>
        </span>
        <h1 class="brand-title">Historical Manuscript OCR Tool</h1>
        <p class="brand-subtitle">With support for TEI friendly Layout Analysis, and PAGE-XML format exports.</p>
      </header>

      <main class="home-main">
        <Transition name="swap" mode="out-in">
          <!-- Home: the two choices -->
          <div v-if="stage === 'choose'" key="choose" class="choices">
            <section
              class="card choice"
              :class="{ 'is-dragging': dragging }"
              aria-labelledby="new-title"
              @dragenter="onDragEnter"
              @dragover="onDragOver"
              @dragleave="onDragLeave"
              @drop="onDrop"
            >
              <div class="card-head">
                <span class="card-icon is-blue" aria-hidden="true">
                  <svg viewBox="0 0 24 24" width="20" height="20"><path d="M12 15V4m0 0L7.5 8.5M12 4l4.5 4.5M4 14v4a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-4" /></svg>
                </span>
                <h2 id="new-title" class="card-title">New manuscript</h2>
                <p class="card-desc">Upload scans or photos of its pages. You'll name it and can adjust the processing options next.</p>
              </div>

              <div class="dropzone" aria-hidden="true" @click="openPicker">
                <span class="dz-icon">
                  <svg viewBox="0 0 24 24" width="28" height="28"><rect x="3.5" y="5" width="17" height="14" rx="2" /><path d="M3.5 15.5l4.6-4.6a1.5 1.5 0 0 1 2.1 0l5.3 5.3M14 13.5l1.4-1.4a1.5 1.5 0 0 1 2.1 0l3 3" /><circle cx="15.5" cy="9" r="1.4" /></svg>
                </span>
                <p class="dz-title">{{ dragging ? 'Drop to add these pages' : 'Drag page images here' }}</p>
                <p class="dz-hint">JPEG, PNG or TIFF · one image per page</p>
              </div>

              <div class="card-foot">
                <p v-if="pickError" class="field-msg is-error" role="alert">
                  <svg class="msg-icon" viewBox="0 0 24 24" width="16" height="16" aria-hidden="true"><circle cx="12" cy="12" r="9" /><path d="M12 7.5v5.5M12 16.4v.1" /></svg>
                  <span>{{ pickError }}</span>
                </p>
                <button ref="uploadButton" type="button" class="btn btn-primary btn-block" @click="openPicker">
                  <svg viewBox="0 0 24 24" width="18" height="18" aria-hidden="true"><path d="M12 15V4m0 0L7.5 8.5M12 4l4.5 4.5M4 14v4a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-4" /></svg>
                  Upload page images
                </button>
              </div>
            </section>

            <section class="card choice" aria-labelledby="load-title">
              <div class="card-head">
                <span class="card-icon is-teal" aria-hidden="true">
                  <svg viewBox="0 0 24 24" width="20" height="20"><path d="M4 6.5A1.5 1.5 0 0 1 5.5 5h3.6a1.5 1.5 0 0 1 1.1.5l1.3 1.4a1.5 1.5 0 0 0 1.1.5h5.9A1.5 1.5 0 0 1 20 8.9v8.6a1.5 1.5 0 0 1-1.5 1.5h-13A1.5 1.5 0 0 1 4 17.5z" /></svg>
                </span>
                <h2 id="load-title" class="card-title">Load manuscript</h2>
                <p class="card-desc">Continue with one you've uploaded before. It opens at the page you last edited.</p>
              </div>

              <div class="picker">
                <div v-if="listState === 'loading'" class="ms-state" aria-busy="true">
                  <span class="sr-only">Loading manuscripts…</span>
                  <div class="skeleton" aria-hidden="true">
                    <span v-for="w in [62, 48, 74, 40, 56]" :key="w" class="skeleton-row" :style="{ width: w + '%' }"></span>
                  </div>
                </div>

                <div v-else-if="listState === 'error'" class="ms-state is-centered" role="alert">
                  <span class="state-icon is-danger" aria-hidden="true">
                    <svg viewBox="0 0 24 24" width="22" height="22"><circle cx="12" cy="12" r="9" /><path d="M12 7.5v5.5M12 16.4v.1" /></svg>
                  </span>
                  <p class="state-title">Couldn't load your manuscripts</p>
                  <p class="state-text">The server didn't answer. Check that it is running.</p>
                  <button type="button" class="btn btn-secondary btn-sm" @click="fetchManuscripts()">Try again</button>
                </div>

                <div v-else-if="!manuscripts.length" class="ms-state is-centered">
                  <span class="state-icon" aria-hidden="true">
                    <svg viewBox="0 0 24 24" width="22" height="22"><path d="M4 6.5A1.5 1.5 0 0 1 5.5 5h3.6a1.5 1.5 0 0 1 1.1.5l1.3 1.4a1.5 1.5 0 0 0 1.1.5h5.9A1.5 1.5 0 0 1 20 8.9v8.6a1.5 1.5 0 0 1-1.5 1.5h-13A1.5 1.5 0 0 1 4 17.5z" /></svg>
                  </span>
                  <p class="state-title">No manuscripts yet</p>
                  <p class="state-text">Upload page images to create your first one.</p>
                </div>

                <template v-else>
                  <div class="search">
                    <svg class="search-icon" viewBox="0 0 24 24" width="16" height="16" aria-hidden="true"><circle cx="11" cy="11" r="6.5" /><path d="M20 20l-4.4-4.4" /></svg>
                    <input
                      ref="filterInput"
                      v-model="filter"
                      type="search"
                      class="search-input"
                      :placeholder="`Filter ${manuscripts.length} manuscripts`"
                      aria-label="Filter manuscripts"
                      aria-controls="ms-list"
                      autocomplete="off"
                      spellcheck="false"
                      @keydown.enter.prevent="openSelected()"
                      @keydown.down.prevent="focusSelectedItem"
                      @keydown.esc="filter = ''"
                    />
                  </div>
                  <div id="ms-list" class="ms-list" role="radiogroup" aria-label="Your manuscripts">
                    <label
                      v-for="m in filtered"
                      :key="m"
                      class="ms-item"
                      :class="{ 'is-selected': selected === m }"
                      @dblclick="openSelected(m)"
                    >
                      <input
                        v-model="selected"
                        type="radio"
                        class="ms-radio"
                        name="existing-manuscript"
                        :value="m"
                        @keydown.enter.prevent="openSelected(m)"
                      />
                      <svg class="ms-icon" viewBox="0 0 24 24" width="16" height="16" aria-hidden="true"><path d="M7 3.5h7l4 4V19a1.5 1.5 0 0 1-1.5 1.5h-9.5A1.5 1.5 0 0 1 5.5 19V5A1.5 1.5 0 0 1 7 3.5z" /><path d="M9 12h6M9 15.5h4" /></svg>
                      <span class="ms-name" :title="m">{{ m }}</span>
                      <span v-if="m === lastOpened" class="ms-tag">Last opened</span>
                      <svg v-if="selected === m" class="ms-check" viewBox="0 0 24 24" width="16" height="16" aria-hidden="true"><path d="M5 12.5l4.5 4.5L19 7.5" /></svg>
                    </label>
                    <p v-if="!filtered.length" class="ms-empty">No manuscripts match “{{ filter.trim() }}”.</p>
                  </div>
                </template>
              </div>

              <div class="card-foot">
                <p v-if="openError" class="field-msg is-error" role="alert">
                  <svg class="msg-icon" viewBox="0 0 24 24" width="16" height="16" aria-hidden="true"><circle cx="12" cy="12" r="9" /><path d="M12 7.5v5.5M12 16.4v.1" /></svg>
                  <span>{{ openError }}</span>
                </p>
                <button
                  type="button"
                  class="btn btn-primary btn-block"
                  :disabled="!selected || opening || listState !== 'ready'"
                  @click="openSelected()"
                >
                  <span v-if="opening" class="spinner" aria-hidden="true"></span>
                  {{ opening ? 'Opening…' : 'Open manuscript' }}
                </button>
              </div>
            </section>
          </div>

          <!-- After images are chosen: name, options, upload -->
          <section v-else key="setup" class="card setup" aria-labelledby="setup-title">
            <button
              type="button"
              class="icon-btn setup-close"
              aria-label="Cancel and go back"
              title="Cancel"
              :disabled="uploading"
              @click="cancelSetup"
            >
              <svg viewBox="0 0 24 24" width="18" height="18" aria-hidden="true"><path d="M6.5 6.5l11 11M17.5 6.5l-11 11" /></svg>
            </button>

            <div class="setup-top">
              <div :key="selectionId" class="stack" aria-hidden="true">
                <div
                  v-for="tile in stackTiles"
                  :key="tile.key"
                  class="tile"
                  :class="{ 'is-front': tile.front }"
                  :style="tile.style"
                >
                  <img v-if="!tile.preview.failed" :src="tile.preview.url" alt="" decoding="async" @error="tile.preview.failed = true" />
                  <span v-else class="tile-fallback">
                    <svg viewBox="0 0 24 24" width="18" height="18"><path d="M7 3.5h7l4 4V19a1.5 1.5 0 0 1-1.5 1.5h-9.5A1.5 1.5 0 0 1 5.5 19V5A1.5 1.5 0 0 1 7 3.5z" /></svg>
                    <span>{{ tile.preview.ext }}</span>
                  </span>
                </div>
                <span class="count-badge">{{ files.length }}</span>
              </div>

              <div class="setup-summary">
                <p class="eyebrow">New manuscript</p>
                <h2 id="setup-title" class="setup-title">
                  <svg :key="selectionId" class="title-check" viewBox="0 0 24 24" width="22" height="22" aria-hidden="true">
                    <circle class="check-circle" cx="12" cy="12" r="11" />
                    <path class="check-path" d="M7 12.4l3.3 3.3L17.2 8.8" />
                  </svg>
                  <span>{{ pagesLabel }} selected</span>
                </h2>
                <p class="setup-files" :title="allFileNames">
                  <span class="setup-file-names">{{ fileSummary }}</span>
                  <span class="setup-file-size">{{ totalSize }}</span>
                </p>
                <p v-if="skippedCount" class="setup-skipped">
                  {{ skippedCount }} {{ skippedCount === 1 ? "file was" : "files were" }} left out because {{ skippedCount === 1 ? "it isn't an image" : "they aren't images" }}.
                </p>
              </div>
            </div>

            <form class="setup-form" novalidate @submit.prevent="submitUpload">
              <fieldset class="setup-fieldset" :disabled="uploading">
                <div class="field">
                  <label for="ms-name" class="field-label">Manuscript name</label>
                  <input
                    id="ms-name"
                    ref="nameInput"
                    v-model="name"
                    type="text"
                    class="text-input"
                    :class="{ 'is-invalid': nameMessage, 'is-warning': !nameMessage && collision }"
                    autocomplete="off"
                    spellcheck="false"
                    :aria-invalid="nameMessage ? 'true' : 'false'"
                    aria-describedby="ms-name-help ms-name-status"
                    @input="nameEdited = true"
                    @blur="nameBlurred = true"
                  />
                  <p id="ms-name-help" class="field-help">This is how it will appear in the manuscript list. Any script is fine.</p>
                  <div id="ms-name-status" aria-live="polite">
                    <p v-if="nameMessage" class="field-msg is-error">
                      <svg class="msg-icon" viewBox="0 0 24 24" width="16" height="16" aria-hidden="true"><circle cx="12" cy="12" r="9" /><path d="M12 7.5v5.5M12 16.4v.1" /></svg>
                      <span>{{ nameMessage }}</span>
                    </p>
                    <div v-else-if="collision" class="callout is-warning">
                      <svg class="callout-icon" viewBox="0 0 24 24" width="18" height="18" aria-hidden="true"><path d="M10.3 4.2a2 2 0 0 1 3.4 0l7.1 12.3a2 2 0 0 1-1.7 3H4.9a2 2 0 0 1-1.7-3z" /><path d="M12 9.5v4M12 16.6v.1" /></svg>
                      <div class="callout-body">
                        <p class="callout-title">“{{ trimmedName }}” already exists</p>
                        <p>Uploading under this name permanently deletes its pages, text-line layouts and transcriptions, and replaces them with these images.</p>
                        <button type="button" class="link-btn" @click="useFreeName">Use “{{ freeName }}” instead</button>
                      </div>
                    </div>
                  </div>
                </div>

                <div class="disclosure" :class="{ 'is-open': optionsOpen }">
                  <button
                    type="button"
                    class="disclosure-toggle"
                    :aria-expanded="optionsOpen ? 'true' : 'false'"
                    aria-controls="upload-options"
                    @click="optionsOpen = !optionsOpen"
                  >
                    <span class="disclosure-title">
                      <svg viewBox="0 0 24 24" width="18" height="18" aria-hidden="true"><path d="M4 7h9M17 7h3M4 17h3M11 17h9" /><circle cx="15" cy="7" r="2" /><circle cx="9" cy="17" r="2" /></svg>
                      Options
                    </span>
                    <span class="disclosure-summary" :class="{ 'is-error': optionsInvalid, 'is-changed': optionsChanged && !optionsInvalid }">{{ optionsSummary }}</span>
                    <svg class="chevron" viewBox="0 0 24 24" width="18" height="18" aria-hidden="true"><path d="M6.5 9.5l5.5 5.5 5.5-5.5" /></svg>
                  </button>

                  <div id="upload-options" class="disclosure-body" role="region" aria-label="Processing options">
                    <div class="disclosure-inner">
                      <p class="options-intro">The defaults work for most scans. Adjust them if characters are missed or merged, or if line outlines look wrong.</p>

                      <div class="option">
                        <div class="option-text">
                          <label for="opt-longest" class="option-label">Resize dimension <span class="option-unit">longest side</span></label>
                          <p id="opt-longest-help" class="option-help">Each page is resized so its longest side has this many pixels before characters are detected. Larger keeps more detail for small or fine script but is slower; smaller is faster. If you change it a lot, scale Min distance by about the same proportion.</p>
                        </div>
                        <div class="option-control">
                          <div class="affix-input" :class="{ 'is-invalid': optionErrors.longestSide }">
                            <input
                              id="opt-longest"
                              ref="longestInput"
                              v-model="longestSide"
                              type="text"
                              inputmode="numeric"
                              class="num-input"
                              autocomplete="off"
                              :aria-invalid="optionErrors.longestSide ? 'true' : 'false'"
                              aria-describedby="opt-longest-help opt-longest-error"
                            />
                            <span class="affix" aria-hidden="true">px</span>
                          </div>
                          <span class="option-default">Default {{ DEFAULTS.longestSide }}</span>
                        </div>
                        <p v-if="optionErrors.longestSide" id="opt-longest-error" class="field-msg is-error option-error">{{ optionErrors.longestSide }}</p>
                      </div>

                      <div class="option">
                        <div class="option-text">
                          <label for="opt-distance" class="option-label">Min distance <span class="option-unit">between characters</span></label>
                          <p id="opt-distance-help" class="option-help">Smallest spacing allowed between two detected character centres, in the detector's pixels. For low-resolution scans or tightly packed characters, lower it (e.g. 10–15) so neighbouring characters aren't merged into one point. Raise it if a single character gets several points.</p>
                        </div>
                        <div class="option-control">
                          <div class="affix-input" :class="{ 'is-invalid': optionErrors.minDistance }">
                            <input
                              id="opt-distance"
                              ref="distanceInput"
                              v-model="minDistance"
                              type="text"
                              inputmode="numeric"
                              class="num-input"
                              autocomplete="off"
                              :aria-invalid="optionErrors.minDistance ? 'true' : 'false'"
                              aria-describedby="opt-distance-help opt-distance-error"
                            />
                            <span class="affix" aria-hidden="true">px</span>
                          </div>
                          <span class="option-default">Default {{ DEFAULTS.minDistance }}</span>
                        </div>
                        <p v-if="optionErrors.minDistance" id="opt-distance-error" class="field-msg is-error option-error">{{ optionErrors.minDistance }}</p>
                      </div>

                      <div class="option">
                        <div class="option-text">
                          <label for="opt-threshold" class="option-label">Binarization threshold <span class="option-unit">optional, 0–1</span></label>
                          <p id="opt-threshold-help" class="option-help">How strongly a pixel must be detected as part of a character to count as ink when line outlines are drawn. Lower (e.g. 0.35) gives looser outlines that catch faint strokes and vowel marks above or below the line; higher (e.g. 0.55) gives tighter outlines that keep close lines apart.</p>
                        </div>
                        <div class="option-control">
                          <div class="affix-input" :class="{ 'is-invalid': optionErrors.threshold }">
                            <input
                              id="opt-threshold"
                              ref="thresholdInput"
                              v-model="threshold"
                              type="text"
                              inputmode="decimal"
                              class="num-input"
                              :placeholder="String(DEFAULT_THRESHOLD)"
                              autocomplete="off"
                              :aria-invalid="optionErrors.threshold ? 'true' : 'false'"
                              aria-describedby="opt-threshold-help opt-threshold-error"
                            />
                          </div>
                          <span class="option-default">Empty uses {{ DEFAULT_THRESHOLD }}</span>
                        </div>
                        <p v-if="optionErrors.threshold" id="opt-threshold-error" class="field-msg is-error option-error">{{ optionErrors.threshold }}</p>
                      </div>

                      <div class="disclosure-foot">
                        <button type="button" class="link-btn" :disabled="!optionsChanged" @click="resetOptions">Reset to defaults</button>
                      </div>
                    </div>
                  </div>
                </div>
              </fieldset>

              <p v-if="pickError" class="field-msg is-error" role="alert">
                <svg class="msg-icon" viewBox="0 0 24 24" width="16" height="16" aria-hidden="true"><circle cx="12" cy="12" r="9" /><path d="M12 7.5v5.5M12 16.4v.1" /></svg>
                <span>{{ pickError }}</span>
              </p>

              <div v-if="uploadError" class="callout is-danger" role="alert">
                <svg class="callout-icon" viewBox="0 0 24 24" width="18" height="18" aria-hidden="true"><circle cx="12" cy="12" r="9" /><path d="M12 7.5v5.5M12 16.4v.1" /></svg>
                <div class="callout-body">
                  <p class="callout-title">{{ uploadErrorTitle }}</p>
                  <p>{{ uploadError }}</p>
                </div>
                <button type="button" class="btn btn-secondary btn-sm" @click="submitUpload">Try again</button>
              </div>

              <div v-if="uploading" class="progress-block">
                <div class="progress-head">
                  <span>{{ progressLabel }}</span>
                  <span v-if="phase === 'uploading'" class="progress-pct">{{ progressPercent }}%</span>
                </div>
                <div
                  class="progress"
                  :class="{ 'is-indeterminate': phase !== 'uploading' }"
                  role="progressbar"
                  aria-label="Upload progress"
                  aria-valuemin="0"
                  aria-valuemax="100"
                  :aria-valuenow="phase === 'uploading' ? progressPercent : undefined"
                  :aria-valuetext="phase === 'uploading' ? `${progressPercent}% uploaded` : progressLabel"
                >
                  <span class="progress-bar" :style="phase === 'uploading' ? { width: progressPercent + '%' } : null"></span>
                </div>
                <p class="progress-note">{{ progressNote }}</p>
              </div>

              <div v-else class="setup-actions">
                <button type="submit" class="btn btn-lg" :class="collision ? 'btn-danger' : 'btn-primary'">
                  {{ collision ? 'Replace manuscript' : 'Create manuscript' }}
                </button>
                <button type="button" class="link-btn" @click="openPicker">Choose different images</button>
              </div>
            </form>
          </section>
        </Transition>
      </main>

      <input
        ref="fileInput"
        type="file"
        class="file-input"
        multiple
        accept="image/*"
        tabindex="-1"
        aria-hidden="true"
        @change="onFileInput"
      />
      <div class="sr-only" aria-live="polite">{{ liveMessage }}</div>
    </div>
  </div>
</template>

<script setup>
import { ref, computed, watch, nextTick, onMounted, onBeforeUnmount } from 'vue'

const emit = defineEmits(['open'])

const API = import.meta.env.VITE_BACKEND_URL
const DEFAULTS = Object.freeze({ longestSide: '3500', minDistance: '20', threshold: '' })
const DEFAULT_THRESHOLD = 0.45
const FALLBACK_NAME = 'my_manuscript'
const LAST_OPENED_KEY = 'hms.home.lastOpenedManuscript'
const IMAGE_EXTENSION = /\.(jpe?g|png|tiff?|bmp|webp|gif|jp2|j2k)$/i
// Fan positions for the thumbnail stack, back to front, keyed by tile count.
const FAN = {
  1: [{ rot: 0, dx: 0, dy: 0 }],
  2: [{ rot: 7, dx: 12, dy: 2 }, { rot: -3, dx: -4, dy: 0 }],
  3: [{ rot: -9, dx: -16, dy: 4 }, { rot: 9, dx: 16, dy: 4 }, { rot: 0, dx: 0, dy: 0 }],
}

// ---------------------------------------------------------------- helpers
const readLastOpened = () => {
  try { return window.localStorage.getItem(LAST_OPENED_KEY) || '' } catch { return '' }
}
const rememberLastOpened = (name) => {
  try { window.localStorage.setItem(LAST_OPENED_KEY, name) } catch { /* storage unavailable */ }
}
const networkMessage = (error) =>
  error instanceof TypeError
    ? "Couldn't reach the server. Check that it is running, then try again."
    : error.message
const formatBytes = (bytes) => {
  if (bytes < 1024) return `${bytes} B`
  if (bytes < 1024 * 1024) return `${Math.round(bytes / 1024)} KB`
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`
}
const stemOf = (fileName) => {
  const base = fileName.split(/[\\/]/).pop() || ''
  const dot = base.lastIndexOf('.')
  return dot > 0 ? base.slice(0, dot) : base
}
const extensionOf = (fileName) => {
  const dot = fileName.lastIndexOf('.')
  return dot > 0 ? fileName.slice(dot + 1).toUpperCase().slice(0, 4) : 'IMG'
}
const isImageFile = (file) => (file.type && file.type.startsWith('image/')) || IMAGE_EXTENSION.test(file.name)

// Returns an error message, or '' when the name is acceptable.
const nameProblem = (raw) => {
  const value = String(raw ?? '').trim()
  if (!value) return 'Enter a name for the manuscript.'
  if (/[\\/]/.test(value)) return 'The name can’t contain / or \\.'
  // The viewer puts the name into request URLs as it is, so these would break it.
  if (/[#?%]/.test(value)) return 'The name can’t contain #, ? or %.'
  if (value.startsWith('.')) return 'The name can’t start with a dot.'
  return ''
}
const isPositiveInteger = (raw) => /^\d+$/.test(String(raw).trim()) && Number(String(raw).trim()) > 0
const parseThreshold = (raw) => {
  const value = String(raw ?? '').trim().replace(',', '.')
  if (value === '') return { empty: true }
  if (!/^(\d+\.?\d*|\.\d+)$/.test(value)) return { invalid: true }
  const number = Number(value)
  if (!Number.isFinite(number) || number < 0 || number > 1) return { invalid: true }
  return { value: number }
}

// ---------------------------------------------------- existing manuscripts
const manuscripts = ref([])
const listState = ref('loading') // loading | ready | error
const lastOpened = ref(readLastOpened())
const filter = ref('')
const selected = ref('')
const opening = ref(false)
const openError = ref('')
const filterInput = ref(null)

// Fetches the list. A silent fetch (before an upload) leaves the card as it is.
const fetchManuscripts = async ({ silent = false } = {}) => {
  if (!silent) listState.value = 'loading'
  try {
    const res = await fetch(`${API}/existing-manuscripts`)
    if (!res.ok) throw new Error(`HTTP ${res.status}`)
    const data = await res.json()
    manuscripts.value = Array.isArray(data) ? data.filter((m) => typeof m === 'string') : []
    listState.value = 'ready'
    if (!selected.value && manuscripts.value.includes(lastOpened.value)) selected.value = lastOpened.value
    return true
  } catch (error) {
    if (!silent) listState.value = 'error'
    console.warn('Could not load the manuscript list', error)
    return false
  }
}

const filtered = computed(() => {
  const query = filter.value.trim().toLocaleLowerCase()
  if (!query) return manuscripts.value
  return manuscripts.value.filter((m) => m.toLocaleLowerCase().includes(query))
})

// Keep the selection visible: filtering selects the first match, so Enter opens it.
watch(filtered, (list) => {
  if (selected.value && list.includes(selected.value)) return
  selected.value = filter.value.trim() && list.length ? list[0] : ''
})
watch(selected, () => { openError.value = '' })

const focusSelectedItem = () => {
  const radios = Array.from(document.querySelectorAll('.home .ms-radio'))
  const target = radios.find((r) => r.checked) || radios[0]
  if (target) {
    target.focus()
    if (!selected.value) selected.value = target.value
  }
}

const openSelected = async (name = selected.value) => {
  if (!name || opening.value) return
  selected.value = name
  opening.value = true
  openError.value = ''
  try {
    const res = await fetch(`${API}/manuscript/${encodeURIComponent(name)}/pages`)
    let data = null
    try { data = await res.json() } catch { data = null }
    if (!res.ok && res.status !== 404) {
      throw new Error(data?.error || `The server answered with an error (${res.status}).`)
    }
    const pages = Array.isArray(data?.pages) ? data.pages : []
    if (!pages.length) {
      openError.value = `“${name}” has no processed pages, so there is nothing to open.`
      return
    }
    const page = data.last_edited && pages.includes(data.last_edited) ? data.last_edited : pages[0]
    rememberLastOpened(name)
    emit('open', { manuscript: name, page })
  } catch (error) {
    openError.value = `Couldn't open “${name}”. ${networkMessage(error)}`
  } finally {
    opening.value = false
  }
}

// ------------------------------------------------------- new manuscript
const stage = ref('choose') // choose | setup
const files = ref([])
const previews = ref([])
const selectionId = ref(0)
const skippedCount = ref(0)
const pickError = ref('')
const dragDepth = ref(0)
const dragging = computed(() => dragDepth.value > 0)
const fileInput = ref(null)
const uploadButton = ref(null)
const liveMessage = ref('')

const name = ref('')
const nameEdited = ref(false)
const nameBlurred = ref(false)
const nameInput = ref(null)

const optionsOpen = ref(false)
const longestSide = ref(DEFAULTS.longestSide)
const minDistance = ref(DEFAULTS.minDistance)
const threshold = ref(DEFAULTS.threshold)
const longestInput = ref(null)
const distanceInput = ref(null)
const thresholdInput = ref(null)

const submitAttempted = ref(false)
const phase = ref('idle') // idle | checking | uploading | processing | opening
const progress = ref(0)
const uploadError = ref('')
const uploadErrorTitle = ref('Upload failed')
const uploading = computed(() => phase.value !== 'idle')
let activeRequest = null

const revokePreviews = () => {
  previews.value.forEach((p) => URL.revokeObjectURL(p.url))
  previews.value = []
}

const uniqueName = (base) => {
  const taken = new Set(manuscripts.value)
  if (!taken.has(base)) return base
  let n = 2
  while (taken.has(`${base}_${n}`)) n += 1
  return `${base}_${n}`
}
const suggestName = (fileName) => {
  let base = stemOf(fileName)
    .replace(/[\p{Nd}\s._()[\]-]+$/u, '')
    .replace(/^[.\s]+/, '')
    .trim()
  if (nameProblem(base)) base = FALLBACK_NAME
  return uniqueName(base)
}

const openPicker = () => {
  if (uploading.value) return
  fileInput.value?.click()
}

const acceptFiles = (list) => {
  if (uploading.value || !list.length) return
  const images = list.filter(isImageFile)
  if (!images.length) {
    pickError.value = list.length === 1
      ? "That file isn't an image. Choose JPEG, PNG or TIFF page images."
      : "None of those files are images. Choose JPEG, PNG or TIFF page images."
    return
  }
  pickError.value = ''
  skippedCount.value = list.length - images.length
  revokePreviews()
  files.value = images
  selectionId.value += 1
  previews.value = images.slice(0, 3).map((file, index) => ({
    key: `${selectionId.value}-${index}`,
    url: URL.createObjectURL(file),
    ext: extensionOf(file.name),
    failed: false,
  }))
  if (!nameEdited.value) name.value = suggestName(images[0].name)
  uploadError.value = ''
  submitAttempted.value = false
  nameBlurred.value = false
  liveMessage.value = `${images.length} page ${images.length === 1 ? 'image' : 'images'} selected. Enter a name for the manuscript.`
  if (stage.value === 'setup') focusName()
  stage.value = 'setup'
}

const onFileInput = (event) => {
  const list = Array.from(event.target.files || [])
  event.target.value = '' // so choosing the same files again still fires a change
  acceptFiles(list)
}

const hasFiles = (event) => Array.from(event.dataTransfer?.types || []).includes('Files')
const onDragEnter = (event) => {
  if (!hasFiles(event)) return
  event.preventDefault()
  dragDepth.value += 1
}
const onDragOver = (event) => {
  if (!hasFiles(event)) return
  event.preventDefault()
  event.dataTransfer.dropEffect = 'copy'
}
const onDragLeave = (event) => {
  if (!hasFiles(event)) return
  dragDepth.value = Math.max(0, dragDepth.value - 1)
}
const onDrop = (event) => {
  if (!hasFiles(event)) return
  event.preventDefault()
  dragDepth.value = 0
  acceptFiles(Array.from(event.dataTransfer.files || []))
}
// A file dropped outside the card would make the browser navigate away to it.
const blockStrayDrop = (event) => { if (hasFiles(event)) event.preventDefault() }

const focusName = async () => {
  await nextTick()
  if (nameInput.value) {
    nameInput.value.focus()
    nameInput.value.select()
  }
}
// The name field mounts with the setup panel; focus it as soon as it exists.
watch(nameInput, (el) => { if (el) focusName() })

const cancelSetup = async () => {
  if (uploading.value) return
  revokePreviews()
  files.value = []
  skippedCount.value = 0
  pickError.value = ''
  uploadError.value = ''
  name.value = ''
  nameEdited.value = false
  stage.value = 'choose'
  liveMessage.value = 'Selection cleared.'
  // Wait for the panel to leave and the cards to come back.
  setTimeout(() => uploadButton.value?.focus(), 260)
}

// Re-suggest when the list arrives late, unless the user already typed a name.
watch(manuscripts, () => {
  if (stage.value === 'setup' && !nameEdited.value && files.value.length) {
    name.value = suggestName(files.value[0].name)
  }
})

const trimmedName = computed(() => name.value.trim())
const nameMessage = computed(() => {
  const problem = nameProblem(name.value)
  if (!problem) return ''
  if (!trimmedName.value && !(nameBlurred.value || submitAttempted.value)) return ''
  return problem
})
const collision = computed(() => !nameProblem(name.value) && manuscripts.value.includes(trimmedName.value))
const freeName = computed(() => (collision.value ? uniqueName(trimmedName.value) : ''))
const useFreeName = () => {
  name.value = freeName.value
  nameEdited.value = true
  focusName()
}

const optionErrors = computed(() => ({
  longestSide: isPositiveInteger(longestSide.value) ? '' : 'Enter a whole number of pixels, greater than 0.',
  minDistance: isPositiveInteger(minDistance.value) ? '' : 'Enter a whole number, greater than 0.',
  threshold: parseThreshold(threshold.value).invalid ? 'Enter a number from 0 to 1, or leave it empty.' : '',
}))
const optionsInvalid = computed(() => Object.values(optionErrors.value).some(Boolean))
const optionsChanged = computed(() =>
  String(longestSide.value).trim() !== DEFAULTS.longestSide ||
  String(minDistance.value).trim() !== DEFAULTS.minDistance ||
  String(threshold.value).trim() !== DEFAULTS.threshold)
const optionsSummary = computed(() => {
  if (optionsInvalid.value) return 'Check the highlighted values'
  if (!optionsChanged.value) return 'Default settings'
  const parts = []
  if (String(longestSide.value).trim() !== DEFAULTS.longestSide) parts.push(`${longestSide.value.trim()} px`)
  if (String(minDistance.value).trim() !== DEFAULTS.minDistance) parts.push(`min distance ${minDistance.value.trim()}`)
  const t = parseThreshold(threshold.value)
  if (!t.empty) parts.push(`threshold ${t.value}`)
  return parts.join(' · ')
})
const resetOptions = () => {
  longestSide.value = DEFAULTS.longestSide
  minDistance.value = DEFAULTS.minDistance
  threshold.value = DEFAULTS.threshold
}

const pagesLabel = computed(() => `${files.value.length} ${files.value.length === 1 ? 'page' : 'pages'}`)
const allFileNames = computed(() => files.value.map((f) => f.name).join('\n'))
const fileSummary = computed(() => {
  const names = files.value.map((f) => f.name)
  if (names.length <= 2) return names.join(' and ')
  return `${names[0]}, ${names[1]} and ${names.length - 2} more`
})
const totalSize = computed(() => formatBytes(files.value.reduce((sum, f) => sum + f.size, 0)))
const stackTiles = computed(() => {
  const shown = previews.value
  const layout = FAN[shown.length] || []
  // Back to front: the first file sits on top.
  return shown.slice().reverse().map((preview, index) => {
    const pos = layout[index]
    const front = index === shown.length - 1
    return {
      key: preview.key,
      preview,
      front,
      style: {
        '--rot': `${pos.rot}deg`,
        '--dx': `${pos.dx}px`,
        '--dy': `${pos.dy}px`,
        zIndex: index + 1,
      },
    }
  })
})

const progressPercent = computed(() => Math.round(progress.value * 100))
const progressLabel = computed(() => ({
  checking: 'Checking the name…',
  uploading: `Uploading ${pagesLabel.value}`,
  processing: 'Resizing pages…',
  opening: 'Opening the first page…',
}[phase.value] || ''))
const progressNote = computed(() => (phase.value === 'processing' || phase.value === 'opening'
  ? 'Large scans can take a minute. Characters are detected on each page when you open it.'
  : 'Keep this tab open until the upload finishes.'))

watch(phase, (value) => {
  if (value === 'uploading') liveMessage.value = `Uploading ${pagesLabel.value}.`
  if (value === 'processing') liveMessage.value = 'Upload complete. Resizing pages.'
})

const sendUpload = (formData) => new Promise((resolve, reject) => {
  const xhr = new XMLHttpRequest()
  activeRequest = xhr
  xhr.open('POST', `${API}/upload`)
  xhr.upload.onprogress = (event) => {
    if (event.lengthComputable && event.total > 0) progress.value = event.loaded / event.total
  }
  xhr.upload.onload = () => {
    progress.value = 1
    phase.value = 'processing'
  }
  xhr.onload = () => {
    activeRequest = null
    let data = null
    try { data = JSON.parse(xhr.responseText) } catch { data = null }
    if (xhr.status >= 200 && xhr.status < 300 && data) {
      resolve(Array.isArray(data.pages) ? data.pages : [])
    } else {
      reject(new Error(data?.error
        ? `The server reported: ${data.error}`
        : `The server answered with an error (${xhr.status || 'no status'}).`))
    }
  }
  xhr.onerror = () => {
    activeRequest = null
    reject(new Error("Couldn't reach the server. Check that it is running, then try again."))
  }
  xhr.onabort = () => {
    activeRequest = null
    reject(new Error('The upload was cancelled.'))
  }
  xhr.send(formData)
})

const failUpload = (title, message) => {
  uploadErrorTitle.value = title
  uploadError.value = message
  phase.value = 'idle'
}

const submitUpload = async () => {
  if (uploading.value || !files.value.length) return
  submitAttempted.value = true
  uploadError.value = ''

  if (nameProblem(name.value)) {
    focusName()
    return
  }
  if (optionsInvalid.value) {
    optionsOpen.value = true
    await nextTick()
    const firstInvalid = [
      [optionErrors.value.longestSide, longestInput],
      [optionErrors.value.minDistance, distanceInput],
      [optionErrors.value.threshold, thresholdInput],
    ].find(([error]) => error)
    firstInvalid?.[1].value?.focus()
    return
  }

  const manuscriptName = trimmedName.value
  // Re-read the list right before uploading: another tab may have created this name.
  phase.value = 'checking'
  const listOk = await fetchManuscripts({ silent: true })
  if (!listOk) {
    failUpload(
      "Couldn't check the name",
      "The server didn't answer, so it isn't possible to tell whether this name is already used. Check that it is running, then try again.",
    )
    return
  }
  if (manuscripts.value.includes(manuscriptName)) {
    const count = files.value.length
    const confirmed = window.confirm(
      `Replace the manuscript “${manuscriptName}”?\n\n` +
      `Its current pages, text-line layouts and transcriptions will be permanently deleted ` +
      `and replaced by the ${count} ${count === 1 ? 'image' : 'images'} you selected. This cannot be undone.`,
    )
    if (!confirmed) {
      phase.value = 'idle'
      liveMessage.value = 'Upload cancelled. Nothing was changed.'
      focusName()
      return
    }
  }

  const formData = new FormData()
  formData.append('manuscriptName', manuscriptName)
  formData.append('longestSide', String(parseInt(longestSide.value, 10)))
  formData.append('minDistance', String(parseInt(minDistance.value, 10)))
  const t = parseThreshold(threshold.value)
  if (!t.empty) formData.append('binarizationThreshold', String(t.value))
  files.value.forEach((file) => formData.append('images', file))

  progress.value = 0
  phase.value = 'uploading'
  try {
    const pages = await sendUpload(formData)
    if (!pages.length) {
      failUpload('No pages were created', 'The upload finished, but the server produced no pages. Check that the files are page images, then try again.')
      return
    }
    phase.value = 'opening'
    rememberLastOpened(manuscriptName)
    emit('open', { manuscript: manuscriptName, page: pages[0] })
  } catch (error) {
    failUpload('Upload failed', error.message)
  }
}

onMounted(() => {
  fetchManuscripts()
  window.addEventListener('dragover', blockStrayDrop)
  window.addEventListener('drop', blockStrayDrop)
})

onBeforeUnmount(() => {
  window.removeEventListener('dragover', blockStrayDrop)
  window.removeEventListener('drop', blockStrayDrop)
  if (activeRequest && phase.value !== 'opening') activeRequest.abort()
  revokePreviews()
})
</script>

<style scoped>
/* ------------------------------------------------------------ tokens */
.home {
  --c-bg: #1e1e1e;
  --c-canvas: #121212;
  --c-surface: #2c2c2c;
  --c-surface-soft: rgba(255, 255, 255, 0.035);
  --c-well: #232323;
  --c-border: #3b3b3b;
  --c-border-alt: #3d3d3d;
  --c-border-strong: #4c4c4c;
  --c-text: #f2f2f2;
  --c-text-2: #b5b5b5;
  /* #8a8a8a is below 4.5:1 on the card surface, so small muted text uses #9e9e9e. */
  --c-text-3: #9e9e9e;
  --c-icon: #8a8a8a;
  --c-eyebrow: #8cb8a7;
  --c-accent: #448aff;
  --c-accent-hover: #5e9bff;
  --c-accent-press: #3a7cf0;
  --c-accent-text: #7eb0ff;
  --c-on-color: #0b1220;
  --c-success: #4caf50;
  --c-warning: #ffb300;
  --c-danger: #ff5252;
  --c-danger-text: #ff8080;
  --c-focus: #00e5ff;
  --r-card: 12px;
  --r-ctl: 8px;
  --shadow-card: 0 1px 0 rgba(255, 255, 255, 0.04) inset, 0 16px 40px -24px rgba(0, 0, 0, 0.7);
  --ease-out: cubic-bezier(0.2, 0.8, 0.2, 1);
  --ease-spring: cubic-bezier(0.34, 1.56, 0.64, 1);

  min-height: 100vh;
  background: var(--c-bg);
  color: var(--c-text);
  font-family: system-ui, -apple-system, "Segoe UI", Roboto, "Noto Sans", "Noto Sans Devanagari", sans-serif;
  font-size: 1rem;
  line-height: 1.5;
  -webkit-font-smoothing: antialiased;
  -moz-osx-font-smoothing: grayscale;
}
.home *,
.home *::before,
.home *::after { box-sizing: border-box; }

.home-inner {
  max-width: 912px;
  margin: 0 auto;
  padding: clamp(32px, 9vh, 88px) 24px 64px;
}

p { margin: 0; }
svg { flex-shrink: 0; }
svg path, svg circle, svg rect {
  fill: none;
  stroke: currentColor;
  stroke-width: 1.75;
  stroke-linecap: round;
  stroke-linejoin: round;
}

.sr-only {
  position: absolute;
  width: 1px;
  height: 1px;
  margin: -1px;
  padding: 0;
  overflow: hidden;
  clip: rect(0 0 0 0);
  white-space: nowrap;
  border: 0;
}
.file-input { display: none; }

/* ------------------------------------------------------------- brand */
.brand {
  display: flex;
  flex-direction: column;
  align-items: center;
  text-align: center;
  margin-bottom: 40px;
}
.brand-mark {
  display: grid;
  place-items: center;
  width: 48px;
  height: 48px;
  margin-bottom: 20px;
  border-radius: var(--r-card);
  border: 1px solid rgba(255, 255, 255, 0.08);
  background: linear-gradient(140deg, rgba(68, 138, 255, 0.28), rgba(140, 184, 167, 0.2));
  color: #e3ecff;
}
.brand-mark svg path { stroke-width: 2; }
.brand-mark svg circle { fill: currentColor; stroke: none; }
.brand-title {
  margin: 0;
  font-size: 1.75rem;
  line-height: 1.25;
  font-weight: 650;
  letter-spacing: -0.015em;
  color: var(--c-text);
  text-wrap: balance;
}
.brand-subtitle {
  margin-top: 8px;
  text-wrap: balance;
  font-size: 1rem;
  color: var(--c-text-2);
}

/* ------------------------------------------------------------- cards */
.choices {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 24px;
}
.card {
  position: relative;
  background: var(--c-surface);
  border: 1px solid var(--c-border);
  border-radius: var(--r-card);
  box-shadow: var(--shadow-card);
}
.choice {
  display: flex;
  flex-direction: column;
  gap: 24px;
  padding: 28px;
  transition: border-color 160ms ease, box-shadow 160ms ease;
}
.card-head {
  display: flex;
  flex-direction: column;
}
.card-icon {
  display: grid;
  place-items: center;
  width: 40px;
  height: 40px;
  margin-bottom: 16px;
  border-radius: var(--r-ctl);
}
.card-icon.is-blue { background: rgba(68, 138, 255, 0.14); color: var(--c-accent-text); }
.card-icon.is-teal { background: rgba(140, 184, 167, 0.14); color: var(--c-eyebrow); }
.card-title {
  margin: 0;
  font-size: 1.25rem;
  line-height: 1.4;
  font-weight: 600;
  letter-spacing: -0.005em;
}
.card-desc {
  margin-top: 4px;
  font-size: 0.875rem;
  line-height: 1.55;
  color: var(--c-text-2);
  min-height: calc(2 * 1.55em);
  text-wrap: pretty;
}
.card-foot {
  display: flex;
  flex-direction: column;
  gap: 12px;
}

/* Drop zone */
.dropzone {
  flex: 1;
  min-height: 280px;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  gap: 4px;
  padding: 24px;
  text-align: center;
  border: 1.5px dashed #575757;
  border-radius: var(--r-ctl);
  background: var(--c-well);
  cursor: pointer;
  transition: border-color 160ms ease, background-color 160ms ease;
}
.dropzone:hover { border-color: #5c5c5c; background: #262626; }
.dz-icon {
  display: grid;
  place-items: center;
  width: 56px;
  height: 56px;
  margin-bottom: 12px;
  border-radius: 50%;
  background: rgba(255, 255, 255, 0.04);
  color: var(--c-icon);
  transition: transform 200ms var(--ease-out), color 160ms ease, background-color 160ms ease;
}
.dz-title { font-size: 0.9375rem; font-weight: 600; color: var(--c-text); }
.dz-hint { font-size: 0.8125rem; color: var(--c-text-3); }
.choice.is-dragging { border-color: rgba(68, 138, 255, 0.6); box-shadow: 0 0 0 4px rgba(68, 138, 255, 0.12), var(--shadow-card); }
.choice.is-dragging .dropzone { border-color: var(--c-accent); border-style: solid; background: rgba(68, 138, 255, 0.08); }
.choice.is-dragging .dz-icon { transform: translateY(-3px); color: var(--c-accent-text); background: rgba(68, 138, 255, 0.16); }

/* Manuscript picker */
.picker {
  /* search + 5.5 rows, so a cut-off row hints that the list scrolls */
  height: 280px;
  display: flex;
  flex-direction: column;
  gap: 8px;
}
.search { position: relative; flex-shrink: 0; }
.search-icon {
  position: absolute;
  left: 12px;
  top: 50%;
  transform: translateY(-50%);
  color: var(--c-icon);
  pointer-events: none;
}
.search-input {
  width: 100%;
  height: 40px;
  margin: 0;
  padding: 0 12px 0 36px;
  font: inherit;
  font-size: 0.875rem;
  color: var(--c-text);
  background: var(--c-well);
  border: 1px solid var(--c-border-alt);
  border-radius: var(--r-ctl);
  -webkit-appearance: none;
  appearance: none;
  transition: border-color 120ms ease, box-shadow 120ms ease;
}
.search-input::-webkit-search-cancel-button { -webkit-appearance: none; display: none; }
.search-input::placeholder { color: var(--c-text-3); opacity: 1; }
.search-input:hover { border-color: var(--c-border-strong); }
.ms-list {
  flex: 1;
  min-height: 0;
  overflow-y: auto;
  padding: 4px;
  border: 1px solid var(--c-border-alt);
  border-radius: var(--r-ctl);
  background: var(--c-well);
  scrollbar-width: thin;
  scrollbar-color: #4a4a4a transparent;
}
.ms-item {
  position: relative;
  display: flex;
  align-items: center;
  gap: 12px;
  height: 40px;
  padding: 0 12px;
  border-radius: 6px;
  font-size: 0.875rem;
  color: var(--c-text-2);
  cursor: pointer;
  user-select: none;
  transition: background-color 100ms ease, color 100ms ease;
}
.ms-item:hover { background: rgba(255, 255, 255, 0.05); color: var(--c-text); }
.ms-item.is-selected {
  background: rgba(68, 138, 255, 0.16);
  color: var(--c-text);
  box-shadow: inset 0 0 0 1px rgba(68, 138, 255, 0.4);
}
.ms-item:has(.ms-radio:focus-visible) { outline: 2px solid var(--c-focus); outline-offset: -2px; }
.ms-radio {
  position: absolute;
  opacity: 0;
  width: 1px;
  height: 1px;
  margin: 0;
  padding: 0;
  pointer-events: none;
}
.ms-icon { color: var(--c-icon); }
.ms-item.is-selected .ms-icon { color: var(--c-accent-text); }
.ms-name {
  flex: 1;
  min-width: 0;
  overflow: hidden;
  white-space: nowrap;
  text-overflow: ellipsis;
}
.ms-tag {
  flex-shrink: 0;
  font-size: 0.68rem;
  letter-spacing: 0.1em;
  text-transform: uppercase;
  color: var(--c-eyebrow);
}
.ms-check { color: var(--c-accent-text); }
.ms-check path { stroke-width: 2.25; }
.ms-empty {
  padding: 24px 12px;
  text-align: center;
  font-size: 0.875rem;
  color: var(--c-text-3);
}
.ms-state {
  flex: 1;
  display: flex;
  flex-direction: column;
  border: 1px solid var(--c-border-alt);
  border-radius: var(--r-ctl);
  background: var(--c-well);
}
.ms-state.is-centered {
  align-items: center;
  justify-content: center;
  gap: 4px;
  padding: 24px;
  text-align: center;
}
.state-icon {
  display: grid;
  place-items: center;
  width: 48px;
  height: 48px;
  margin-bottom: 12px;
  border-radius: 50%;
  background: rgba(255, 255, 255, 0.04);
  color: var(--c-icon);
}
.state-icon.is-danger { background: rgba(255, 82, 82, 0.1); color: var(--c-danger-text); }
.state-title { font-size: 0.9375rem; font-weight: 600; color: var(--c-text); }
.state-text { font-size: 0.8125rem; color: var(--c-text-3); }
.ms-state .btn { margin-top: 12px; }
.skeleton { display: flex; flex-direction: column; gap: 0; padding: 4px; }
.skeleton-row {
  display: block;
  height: 12px;
  margin: 14px 12px;
  border-radius: 6px;
  background: linear-gradient(90deg, #2e2e2e 0%, #383838 50%, #2e2e2e 100%);
  background-size: 200% 100%;
  animation: shimmer 1.4s linear infinite;
}

/* ----------------------------------------------------------- buttons */
.btn {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 8px;
  height: 40px;
  margin: 0;
  padding: 0 16px;
  border: 1px solid transparent;
  border-radius: var(--r-ctl);
  font: inherit;
  font-size: 0.875rem;
  font-weight: 600;
  line-height: 1;
  white-space: nowrap;
  cursor: pointer;
  transition: background-color 120ms ease, border-color 120ms ease, color 120ms ease, transform 80ms ease;
}
.btn:active:not(:disabled) { transform: translateY(1px); }
.btn-block { width: 100%; }
.btn-lg { height: 44px; padding: 0 24px; font-size: 0.9375rem; min-width: 208px; }
.btn-sm { height: 32px; padding: 0 12px; font-size: 0.8125rem; }
.btn-primary { background: var(--c-accent); color: var(--c-on-color); }
.btn-primary:hover:not(:disabled) { background: var(--c-accent-hover); }
.btn-primary:active:not(:disabled) { background: var(--c-accent-press); }
.btn-danger { background: var(--c-danger); color: #1f0505; }
.btn-danger:hover:not(:disabled) { background: #ff6b6b; }
.btn-secondary { background: transparent; border-color: var(--c-border-strong); color: var(--c-text); }
.btn-secondary:hover:not(:disabled) { background: rgba(255, 255, 255, 0.06); border-color: #5c5c5c; }
.btn:disabled {
  background: #333;
  border-color: var(--c-border-alt);
  color: var(--c-icon);
  cursor: not-allowed;
}
/* A primary action waiting for input keeps a faint accent, so both cards read as equals. */
.btn-primary:disabled {
  background: rgba(68, 138, 255, 0.12);
  border-color: rgba(68, 138, 255, 0.18);
  color: #7f8ba3;
}
.link-btn {
  margin: 0;
  padding: 0;
  border: 0;
  background: none;
  font: inherit;
  font-size: 0.875rem;
  font-weight: 500;
  color: var(--c-accent-text);
  text-decoration: underline;
  text-decoration-color: transparent;
  text-underline-offset: 3px;
  cursor: pointer;
  border-radius: 4px;
  transition: text-decoration-color 120ms ease, color 120ms ease;
}
.link-btn:hover:not(:disabled) { text-decoration-color: currentColor; }
.link-btn:disabled { background: none; color: var(--c-icon); cursor: not-allowed; }
.icon-btn {
  display: grid;
  place-items: center;
  width: 36px;
  height: 36px;
  margin: 0;
  padding: 0;
  border: 0;
  border-radius: var(--r-ctl);
  background: transparent;
  color: var(--c-text-3);
  cursor: pointer;
  transition: background-color 120ms ease, color 120ms ease;
}
.icon-btn:hover:not(:disabled) { background: rgba(255, 255, 255, 0.06); color: var(--c-text); }
.icon-btn:disabled { background: transparent; opacity: 0.4; cursor: not-allowed; }
.spinner {
  width: 14px;
  height: 14px;
  border-radius: 50%;
  border: 2px solid currentColor;
  border-right-color: transparent;
  animation: spin 700ms linear infinite;
}

/* Focus: one visible ring for every control. */
.home :focus { outline: none; }
.home :focus-visible { outline: 2px solid var(--c-focus); outline-offset: 2px; }
.ms-radio:focus-visible { outline: none; }

/* -------------------------------------------------------- setup panel */
.setup {
  max-width: 616px;
  margin: 0 auto;
  padding: 32px;
}
.setup-close { position: absolute; top: 16px; right: 16px; }
.setup-top {
  display: flex;
  align-items: center;
  gap: 24px;
  padding-bottom: 24px;
  margin-bottom: 24px;
  border-bottom: 1px solid var(--c-border);
}
.setup-summary { min-width: 0; flex: 1; padding-right: 32px; }
.eyebrow {
  font-size: 0.68rem;
  line-height: 1.4;
  letter-spacing: 0.1em;
  text-transform: uppercase;
  color: var(--c-eyebrow);
  margin-bottom: 4px;
}
.setup-title {
  display: flex;
  align-items: center;
  gap: 8px;
  margin: 0;
  font-size: 1.25rem;
  line-height: 1.4;
  font-weight: 600;
}
.setup-files {
  display: flex;
  gap: 8px;
  margin-top: 4px;
  font-size: 0.8125rem;
  color: var(--c-text-2);
  min-width: 0;
}
.setup-file-names { min-width: 0; overflow: hidden; white-space: nowrap; text-overflow: ellipsis; }
.setup-file-size { flex-shrink: 0; color: var(--c-text-3); }
.setup-file-size::before { content: "·"; margin-right: 8px; }
.setup-skipped { margin-top: 4px; font-size: 0.8125rem; color: var(--c-warning); }

/* Thumbnail stack */
.stack {
  position: relative;
  flex-shrink: 0;
  width: 152px;
  height: 104px;
}
.tile {
  position: absolute;
  left: 20px;
  top: 22px;
  width: 112px;
  height: 64px;
  overflow: hidden;
  border-radius: 6px;
  border: 1px solid rgba(255, 255, 255, 0.16);
  background: #34312c;
  box-shadow: 0 8px 18px -6px rgba(0, 0, 0, 0.7);
  transform-origin: 50% 90%;
  transform: translate(var(--dx), var(--dy)) rotate(var(--rot));
  animation: fan-in 340ms var(--ease-spring) 100ms both;
}
.tile.is-front { animation: drop-in 300ms var(--ease-out) both; }
.tile img { display: block; width: 100%; height: 100%; object-fit: cover; }
.tile-fallback {
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  gap: 2px;
  width: 100%;
  height: 100%;
  background: #333;
  color: var(--c-text-2);
  font-size: 0.68rem;
  font-weight: 600;
  letter-spacing: 0.08em;
}
.count-badge {
  position: absolute;
  z-index: 10;
  top: 8px;
  right: 2px;
  min-width: 28px;
  height: 28px;
  padding: 0 8px;
  display: grid;
  place-items: center;
  border-radius: 999px;
  border: 3px solid var(--c-surface);
  background: var(--c-accent);
  color: var(--c-on-color);
  font-size: 0.8125rem;
  font-weight: 700;
  line-height: 1;
  font-variant-numeric: tabular-nums;
  animation: pop 220ms var(--ease-spring) 300ms both;
}
.title-check { width: 22px; height: 22px; overflow: visible; }
.title-check .check-circle { fill: var(--c-success); stroke: none; transform-origin: center; transform-box: fill-box; animation: pop 200ms var(--ease-spring) 160ms both; }
.title-check .check-path {
  stroke: var(--c-on-color);
  stroke-width: 2.5;
  stroke-dasharray: 16;
  stroke-dashoffset: 0;
  animation: draw 240ms var(--ease-out) 260ms both;
}

/* Form */
.setup-form { display: flex; flex-direction: column; gap: 24px; }
.setup-fieldset {
  display: flex;
  flex-direction: column;
  gap: 24px;
  min-width: 0;
  margin: 0;
  padding: 0;
  border: 0;
}
.field { display: flex; flex-direction: column; gap: 8px; }
.field-label { font-size: 0.875rem; font-weight: 600; color: var(--c-text); }
.field-help { font-size: 0.8125rem; color: var(--c-text-3); }
.text-input {
  width: 100%;
  height: 44px;
  margin: 0;
  padding: 0 14px;
  font: inherit;
  font-size: 1rem;
  color: var(--c-text);
  background: var(--c-well);
  border: 1px solid var(--c-border-strong);
  border-radius: var(--r-ctl);
  transition: border-color 120ms ease, box-shadow 120ms ease;
}
.text-input:hover { border-color: #5c5c5c; }
.text-input.is-warning { border-color: rgba(255, 179, 0, 0.7); }
.text-input.is-invalid { border-color: var(--c-danger); }
.text-input:focus-visible,
.search-input:focus-visible {
  outline: none;
  border-color: var(--c-focus);
  box-shadow: 0 0 0 1px var(--c-focus);
}
.setup-fieldset:disabled .text-input,
.setup-fieldset:disabled .affix-input { opacity: 0.6; }

.field-msg {
  display: flex;
  align-items: flex-start;
  gap: 6px;
  font-size: 0.8125rem;
  line-height: 1.45;
}
.field-msg.is-error { color: var(--c-danger-text); }
.msg-icon { margin-top: 1px; }

.callout {
  display: flex;
  align-items: flex-start;
  gap: 12px;
  padding: 12px 16px;
  border: 1px solid;
  border-radius: var(--r-ctl);
  font-size: 0.8125rem;
  line-height: 1.5;
}
.callout-icon { margin-top: 1px; }
.callout-body { flex: 1; min-width: 0; display: flex; flex-direction: column; gap: 2px; }
.callout-body .link-btn { align-self: flex-start; margin-top: 6px; font-size: 0.8125rem; }
.callout-title { font-weight: 600; }
.callout.is-warning { background: rgba(255, 179, 0, 0.08); border-color: rgba(255, 179, 0, 0.4); color: #efe3c6; }
.callout.is-warning .callout-icon,
.callout.is-warning .callout-title { color: var(--c-warning); }
.callout.is-warning .callout-title { overflow-wrap: anywhere; }
.callout.is-danger { align-items: center; background: rgba(255, 82, 82, 0.08); border-color: rgba(255, 82, 82, 0.45); color: #f3d6d6; }
.callout.is-danger .callout-icon,
.callout.is-danger .callout-title { color: var(--c-danger-text); }

/* Options disclosure */
.disclosure {
  border: 1px solid var(--c-border);
  border-radius: var(--r-ctl);
  background: var(--c-surface-soft);
}
.disclosure-toggle {
  display: flex;
  align-items: center;
  gap: 12px;
  width: 100%;
  min-height: 52px;
  margin: 0;
  padding: 0 16px;
  border: 0;
  border-radius: var(--r-ctl);
  background: transparent;
  color: var(--c-text);
  font: inherit;
  text-align: left;
  cursor: pointer;
  transition: background-color 120ms ease;
}
.disclosure-toggle:hover:not(:disabled) { background: rgba(255, 255, 255, 0.03); }
.disclosure-toggle:disabled { background: transparent; cursor: default; }
.disclosure-title {
  display: inline-flex;
  align-items: center;
  gap: 10px;
  font-size: 0.875rem;
  font-weight: 600;
}
.disclosure-title svg { color: var(--c-icon); }
.disclosure-summary {
  flex: 1;
  min-width: 0;
  text-align: right;
  font-size: 0.8125rem;
  color: var(--c-text-3);
  overflow: hidden;
  white-space: nowrap;
  text-overflow: ellipsis;
}
.disclosure-summary.is-changed { color: var(--c-accent-text); }
.disclosure-summary.is-error { color: var(--c-danger-text); }
.chevron { color: var(--c-text-3); transition: transform 200ms var(--ease-out); }
.disclosure.is-open .chevron { transform: rotate(180deg); }
.disclosure-body {
  display: grid;
  grid-template-rows: 0fr;
  visibility: hidden;
  transition: grid-template-rows 220ms var(--ease-out), visibility 0s linear 220ms;
}
.disclosure.is-open .disclosure-body {
  grid-template-rows: 1fr;
  visibility: visible;
  transition: grid-template-rows 220ms var(--ease-out), visibility 0s;
}
.disclosure-inner { min-height: 0; overflow: hidden; padding: 0 16px; }
.options-intro {
  padding: 16px 0;
  border-top: 1px solid var(--c-border);
  font-size: 0.8125rem;
  color: var(--c-text-3);
}
.option {
  display: grid;
  grid-template-columns: minmax(0, 1fr) 136px;
  column-gap: 24px;
  row-gap: 8px;
  padding: 16px 0;
  border-top: 1px solid var(--c-border);
}
.option-label {
  display: block;
  margin-bottom: 4px;
  font-size: 0.875rem;
  font-weight: 600;
  color: var(--c-text);
}
.option-unit {
  margin-left: 6px;
  font-weight: 400;
  font-size: 0.8125rem;
  color: var(--c-text-3);
}
.option-help { font-size: 0.8125rem; line-height: 1.55; color: var(--c-text-2); text-wrap: pretty; }
.option-control { display: flex; flex-direction: column; gap: 6px; }
.affix-input {
  display: flex;
  align-items: center;
  height: 40px;
  border: 1px solid var(--c-border-strong);
  border-radius: var(--r-ctl);
  background: var(--c-well);
  transition: border-color 120ms ease, box-shadow 120ms ease;
}
.affix-input:hover { border-color: #5c5c5c; }
.affix-input.is-invalid { border-color: var(--c-danger); }
.affix-input:focus-within { border-color: var(--c-focus); box-shadow: 0 0 0 1px var(--c-focus); }
.num-input {
  flex: 1;
  min-width: 0;
  height: 100%;
  margin: 0;
  padding: 0 12px;
  border: 0;
  background: transparent;
  color: var(--c-text);
  font: inherit;
  font-size: 0.9375rem;
  text-align: right;
  font-variant-numeric: tabular-nums;
}
.num-input::placeholder { color: var(--c-text-3); opacity: 1; }
.num-input:focus-visible { outline: none; }
.affix {
  padding-right: 12px;
  font-size: 0.8125rem;
  color: var(--c-text-3);
}
.option-default { font-size: 0.75rem; color: var(--c-text-3); text-align: right; }
.option-error { grid-column: 1 / -1; }
.disclosure-foot {
  display: flex;
  justify-content: flex-end;
  padding: 12px 0 16px;
  border-top: 1px solid var(--c-border);
}
.disclosure-foot .link-btn { font-size: 0.8125rem; }

/* Upload progress */
.progress-block { display: flex; flex-direction: column; gap: 8px; }
.progress-head {
  display: flex;
  justify-content: space-between;
  font-size: 0.875rem;
  font-weight: 600;
}
.progress-pct { color: var(--c-text-2); font-variant-numeric: tabular-nums; font-weight: 500; }
.progress {
  position: relative;
  height: 6px;
  overflow: hidden;
  border-radius: 999px;
  background: rgba(255, 255, 255, 0.08);
}
.progress-bar {
  position: absolute;
  inset: 0 auto 0 0;
  width: 0;
  border-radius: inherit;
  background: var(--c-accent);
  transition: width 160ms linear;
}
.progress.is-indeterminate .progress-bar {
  width: 40%;
  transition: none;
  animation: indeterminate 1.1s cubic-bezier(0.45, 0, 0.25, 1) infinite;
}
.progress-note { font-size: 0.8125rem; color: var(--c-text-3); }

.setup-actions {
  display: flex;
  align-items: center;
  gap: 24px;
  flex-wrap: wrap;
}

/* --------------------------------------------------------- transitions */
.swap-enter-active { transition: opacity 200ms var(--ease-out), transform 200ms var(--ease-out); }
.swap-leave-active { transition: opacity 80ms ease, transform 80ms ease; }
.swap-enter-from { opacity: 0; transform: translateY(8px) scale(0.99); }
.swap-leave-to { opacity: 0; transform: scale(0.99); }

@keyframes drop-in {
  from { opacity: 0; transform: translate(0, 14px) scale(0.86); }
  to { opacity: 1; transform: translate(var(--dx), var(--dy)) rotate(var(--rot)); }
}
@keyframes fan-in {
  from { opacity: 0; transform: translate(0, 4px) rotate(0deg) scale(0.92); }
  to { opacity: 1; transform: translate(var(--dx), var(--dy)) rotate(var(--rot)); }
}
@keyframes pop {
  0% { opacity: 0; transform: scale(0.4); }
  70% { opacity: 1; transform: scale(1.12); }
  100% { opacity: 1; transform: scale(1); }
}
@keyframes draw {
  from { stroke-dashoffset: 16; }
  to { stroke-dashoffset: 0; }
}
@keyframes shimmer {
  from { background-position: 200% 0; }
  to { background-position: -200% 0; }
}
@keyframes spin { to { transform: rotate(360deg); } }
@keyframes indeterminate {
  from { left: -40%; }
  to { left: 100%; }
}

/* -------------------------------------------------------- responsive */
@media (max-width: 720px) {
  .home-inner { padding: 32px 16px 48px; }
  .brand { margin-bottom: 32px; }
  .brand-mark { width: 44px; height: 44px; margin-bottom: 16px; }
  .brand-title { font-size: 1.5rem; }
  .brand-subtitle { font-size: 0.9375rem; }
  .choices { grid-template-columns: minmax(0, 1fr); gap: 16px; }
  .choice { padding: 20px; gap: 20px; }
  .card-desc { min-height: 0; }
  .dropzone { min-height: 168px; }
  .setup { padding: 24px 20px; }
  .setup-close { top: 12px; right: 12px; }
}
@media (max-width: 560px) {
  .setup-top { flex-direction: column; align-items: flex-start; gap: 16px; }
  .setup-summary { padding-right: 0; width: 100%; }
  .option { grid-template-columns: minmax(0, 1fr); }
  .option-control { flex-direction: row; align-items: center; gap: 12px; }
  .option-control .affix-input { width: 148px; }
  .option-default { text-align: left; }
  .setup-actions { flex-direction: column; align-items: stretch; gap: 16px; }
  .setup-actions .btn-lg { min-width: 0; width: 100%; }
  .setup-actions .link-btn { align-self: center; }
  .callout.is-danger { flex-wrap: wrap; }
}

@media (prefers-reduced-motion: reduce) {
  .home *,
  .home *::before,
  .home *::after {
    animation-duration: 0.01ms !important;
    animation-delay: 0ms !important;
    animation-iteration-count: 1 !important;
    transition-duration: 0.01ms !important;
    transition-delay: 0ms !important;
  }
  .skeleton-row { animation: none !important; }
  .progress.is-indeterminate .progress-bar { animation: none !important; left: 0; width: 100%; opacity: 0.5; }
  .spinner { animation: none !important; border-right-color: currentColor; opacity: 0.6; }
}
</style>
