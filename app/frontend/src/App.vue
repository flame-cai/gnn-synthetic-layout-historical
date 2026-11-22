<template>
  <div class="app-container">
    <div v-if="!currentManuscript">
      <!-- Home: new manuscript or load an existing one. It refetches the list each time it mounts. -->
      <HomeScreen @open="openManuscript" />
    </div>

    <div v-else>
      <!-- Main Workstation -->
      <ManuscriptViewer
        :manuscriptName="currentManuscript"
        :pageName="currentPage"
        @page-changed="handlePageChange"
        @back="resetSelection"
      />
    </div>
  </div>
</template>

<script setup>

import { ref } from 'vue'
import HomeScreen from './components/HomeScreen.vue'
import ManuscriptViewer from './components/ManuscriptViewer.vue'

// Basic State
const currentManuscript = ref(null)
const currentPage = ref(null)

// The home screen hands over the manuscript to open and the page to start on
// (the last edited page of an existing manuscript, the first page of a new one).
const openManuscript = ({ manuscript, page }) => {
  currentPage.value = page
  currentManuscript.value = manuscript
}

const handlePageChange = (newPage) => {
  currentPage.value = newPage
}

// Back to the home screen, which remounts and refetches the manuscript list.
const resetSelection = () => {
  currentManuscript.value = null
  currentPage.value = null
}
</script>

<style>
body { margin: 0; font-family: sans-serif; background: #222; color: white; }
.app-container { display: flex; flex-direction: column; height: 100vh; }
input { padding: 8px; background: #444; border: 1px solid #555; color: white; margin-top: 5px; }
button { padding: 10px; background: #4CAF50; color: white; border: none; cursor: pointer; }
button:disabled { background: #555; }
</style>
