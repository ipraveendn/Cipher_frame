import React, { useState } from 'react';
import { ToastProvider } from './context/ToastContext';
import { AppShell } from './components/layout/AppShell';
import { OverviewPage } from './pages/OverviewPage';
import { HideMessagePage } from './pages/HideMessagePage';
import { ExtractMessagePage } from './pages/ExtractMessagePage';
import { ImageQualityPage } from './pages/ImageQualityPage';
import { AIAnalysisPage } from './pages/AIAnalysisPage';
import { SecurityRobustnessPage } from './pages/SecurityRobustnessPage';
import { AboutPage } from './pages/AboutPage';
import type { NavigationTab } from './types';

export const App: React.FC = () => {
  const [activeTab, setActiveTab] = useState<NavigationTab>('overview');

  const renderActivePage = () => {
    switch (activeTab) {
      case 'overview':
        return <OverviewPage onNavigate={setActiveTab} />;
      case 'hide':
        return <HideMessagePage />;
      case 'extract':
        return <ExtractMessagePage />;
      case 'analysis':
        return <AIAnalysisPage />;
      case 'quality':
        return <ImageQualityPage />;
      case 'security':
        return <SecurityRobustnessPage />;
      case 'about':
        return <AboutPage />;
      default:
        return <OverviewPage onNavigate={setActiveTab} />;
    }
  };

  return (
    <ToastProvider>
      <AppShell activeTab={activeTab} onSelectTab={setActiveTab}>
        {renderActivePage()}
      </AppShell>
    </ToastProvider>
  );
};

export default App;
