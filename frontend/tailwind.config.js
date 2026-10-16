/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        page: '#F8FAFC',
        card: '#FFFFFF',
        'text-primary': '#111827',
        'text-secondary': '#64748B',
        brand: {
          DEFAULT: '#0F766E',
          hover: '#0D655E',
          dark: '#115E59',
          light: '#F0FDFA',
          border: '#CCFBF1',
        },
        accent: {
          blue: '#2563EB',
          'blue-light': '#EFF6FF',
          'blue-border': '#DBEAFE',
        },
        border: {
          DEFAULT: '#E2E8F0',
          subtle: '#F1F5F9',
        },
        muted: '#F1F5F9',
      },
      fontFamily: {
        sans: [
          'Inter',
          '-apple-system',
          'BlinkMacSystemFont',
          '"Segoe UI"',
          'Roboto',
          'sans-serif',
        ],
      },
    },
  },
  plugins: [],
}
