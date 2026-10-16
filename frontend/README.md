# CipherFrame — Frontend Application

**Private information. Hidden in plain sight.**

Modern, production-grade cybersecurity SaaS web application built with **React**, **Vite**, **TypeScript**, and **Tailwind CSS** for the College Major Project:
*“Development of an AI-Based Adaptive Image Embedding Framework for Secure Information Concealment”*

---

## 1. Tech Stack

- **Framework**: React 19 + TypeScript + Vite
- **Styling**: Tailwind CSS (Tailwind v3) with custom design tokens
- **Typography**: Inter (-apple-system, BlinkMacSystemFont, "Segoe UI", Roboto)
- **Icons**: Lucide React
- **Design Inspiration**: Linear, Stripe, and Vercel minimalist SaaS aesthetics
- **Color System**:
  - Main Background: `#F8FAFC`
  - Cards & Containers: `#FFFFFF`
  - Primary Text: `#111827`
  - Secondary Text: `#64748B`
  - Brand Teal: `#0F766E` (Light: `#F0FDFA`, Border: `#CCFBF1`)
  - Accent Blue: `#2563EB` (Light: `#EFF6FF`, Border: `#DBEAFE`)
  - Borders: `#E2E8F0`

---

## 2. Directory Structure

```
frontend/
├── index.html                   # HTML entrypoint with Inter font & CipherFrame metadata
├── package.json                 # Node dependencies and scripts
├── tsconfig.json                # TypeScript strict configuration
├── vite.config.ts               # Vite configuration
├── tailwind.config.js           # Design system color and font tokens
├── postcss.config.js            # PostCSS configuration
├── public/
│   └── favicon.svg              # Shield and stego matrix favicon
└── src/
    ├── main.tsx                 # React DOM mount point
    ├── App.tsx                  # Root app with toast provider and tab router
    ├── index.css                # Tailwind directives and clean scrollbars
    ├── types/
    │   └── index.ts             # TypeScript interfaces and navigation types
    ├── context/
    │   └── ToastContext.tsx     # Toast notification system
    ├── components/
    │   ├── icons/
    │   │   └── Logo.tsx         # CipherFrame shield-and-carrier logo
    │   ├── layout/
    │   │   ├── Header.tsx       # 72px clean white header with responsive nav
    │   │   ├── AppShell.tsx     # Centered layout shell (max-w-[1280px])
    │   │   └── Footer.tsx       # Minimalist SaaS footer
    │   └── ui/
    │       ├── Button.tsx       # Design system buttons (primary, secondary, outline, ghost)
    │       ├── Card.tsx         # Modular card containers (Header, Content, Footer)
    │       ├── PageHeader.tsx   # Consistent title, description, and badge header
    │       ├── StatusBadge.tsx  # Compact status badges (Research Prototype, etc.)
    │       ├── UploadDropzone.tsx # Drag-and-drop file upload with live dimension reader
    │       ├── ImagePreview.tsx # Resolution, format, and 1-LSB carrier capacity telemetry
    │       ├── TextArea.tsx     # White-filled textarea with character counter
    │       ├── PasswordInput.tsx# Password input with show/hide toggle
    │       ├── MetricCard.tsx   # Clean metric scorecards with tooltips
    │       ├── EmptyState.tsx   # Reusable empty placeholder
    │       └── WorkflowStepper.tsx # 6-step horizontal steganographic pipeline
    └── pages/
        ├── OverviewPage.tsx     # Hero, 2 action cards, 6-step workflow, scope
        ├── HideMessagePage.tsx  # 2-col layout: cover upload, message, passphrase, preview
        ├── ExtractMessagePage.tsx # Stego PNG upload, passphrase, stateful result panel
        ├── ImageQualityPage.tsx # Side-by-side comparison, 5 metrics (PSNR, SSIM, MSE, BPP)
        └── AboutPage.tsx        # Academic title, problem statement, architecture, roadmap
```

---

## 3. Installation & Local Execution (Windows PowerShell)

In Windows PowerShell, navigate to the `frontend/` directory:

```powershell
cd "c:\Users\prave\OneDrive\Major Project\frontend"
```

### Step 1: Install Dependencies
```powershell
npm install
```

### Step 2: Build Production Bundle (Verification)
```powershell
npm run build
```

### Step 3: Start Development Server
```powershell
npm run dev
```

Open your browser at:
```
http://localhost:5173
```

---

## 4. Key Interactive Features Implemented

1. **Top Navigation**:
   - Header with brand logo, "CipherFrame", "Research Prototype" badge, and 5 navigation tabs.
   - Active tab highlighting in teal (`#0F766E`).
   - Responsive mobile navigation drawer menu.

2. **Overview Page**:
   - Hero section with title *"Secure Image Concealment"*.
   - Two action cards: *"Hide a Message"* and *"Extract a Message"* linking directly to respective screens.
   - 6-step horizontal concealment sequence: Prepare $\to$ Encrypt $\to$ Embed $\to$ Transfer $\to$ Extract $\to$ Authenticate.
   - Research scope cards detailing Milestone 1 baseline vs. future AI adaptive selection.

3. **Hide Message Page**:
   - Client-side drag-and-drop cover image upload with real-time dimension parsing ($W \times H$) and file size display.
   - Secret message multiline text area with live character and byte counter.
   - Passphrase input with show/hide toggle and confirmation check.
   - Dynamic 1-LSB carrier capacity calculation: warns if message exceeds capacity.
   - Prominent teal button *"Prepare Stego Image"* displaying a backend-pending toast notification.

4. **Extract Message Page**:
   - Lossless stego PNG dropzone.
   - Decryption passphrase input with show/hide toggle.
   - *"Extract Message"* action button.
   - Stateful extraction result panel with interactive switcher between Initial, Pending, Success (verified tag with copy button), and Failure (authentication mismatch).

5. **Image Quality Page**:
   - Dual-container side-by-side comparison (Cover vs. Stego).
   - Metrics scorecard grid: **PSNR**, **SSIM**, **MSE**, **Payload Size**, and **Bits Per Pixel (BPP)**.
   - "Load Sample Pair" action for instantaneous visual testing of layout with real data.
   - Scientific note regarding spatial LSB detectability under statistical steganalysis.

6. **About Page**:
   - Formal academic title: *“Development of an AI-Based Adaptive Image Embedding Framework for Secure Information Concealment”*.
   - Problem statement and research objectives.
   - 3-tier architecture diagram (*Cryptographic*, *Spatial Carrier*, *Adaptive AI*).
   - 3-phase milestone tracker distinguishing current Phase 1 (30%) from future Phases 2 & 3.
