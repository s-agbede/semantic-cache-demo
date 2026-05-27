import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig({
  plugins: [react()],
  base: '/ui/',
  server: {
    // Proxy API calls to the FastAPI backend during local development.
    proxy: {
      '/session': 'http://127.0.0.1:8000',
      '/chat': 'http://127.0.0.1:8000',
      '/metrics': 'http://127.0.0.1:8000',
      '/admin': 'http://127.0.0.1:8000',
      '/export': 'http://127.0.0.1:8000',
    },
  },
})
