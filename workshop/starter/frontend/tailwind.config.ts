import type { Config } from 'tailwindcss'

export default {
  content: ['./index.html', './src/**/*.{ts,tsx}'],
  theme: {
    extend: {
      colors: {
        bg: '#f5f7fa',
        panel: '#ffffff',
        border: '#d6dde8',
        text: '#111827',
        muted: '#4b5563',
        accent: '#2563eb',
      },
    },
  },
  plugins: [],
} satisfies Config
