import React from 'react';
import { Header } from './Header';
import { Footer } from './Footer';
import type { NavigationTab } from '../../types';

interface AppShellProps {
  activeTab: NavigationTab;
  onSelectTab: (tab: NavigationTab) => void;
  children: React.ReactNode;
}

export const AppShell: React.FC<AppShellProps> = ({
  activeTab,
  onSelectTab,
  children,
}) => {
  return (
    <div className="min-h-screen flex flex-col bg-[#F8FAFC]">
      <Header activeTab={activeTab} onSelectTab={onSelectTab} />
      <main className="flex-1 w-full max-w-[1280px] mx-auto px-4 sm:px-6 lg:px-8 py-6 sm:py-8">
        {children}
      </main>
      <Footer />
    </div>
  );
};
