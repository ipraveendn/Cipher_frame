import React, { useState } from 'react';
import { Logo } from '../icons/Logo';
import { StatusBadge } from '../ui/StatusBadge';
import type { NavigationTab } from '../../types';
import { Menu, X, Shield, Eye, EyeOff, BarChart2, Info, Lock, Brain, ShieldAlert } from 'lucide-react';

interface HeaderProps {
  activeTab: NavigationTab;
  onSelectTab: (tab: NavigationTab) => void;
}

export const Header: React.FC<HeaderProps> = ({ activeTab, onSelectTab }) => {
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  const navItems: { id: NavigationTab; label: string; icon: React.ReactNode }[] = [
    { id: 'overview', label: 'Overview', icon: <Shield className="w-4 h-4" /> },
    { id: 'hide', label: 'Hide Message', icon: <EyeOff className="w-4 h-4" /> },
    { id: 'extract', label: 'Extract Message', icon: <Eye className="w-4 h-4" /> },
    { id: 'analysis', label: 'AI Analysis', icon: <Brain className="w-4 h-4" /> },
    { id: 'quality', label: 'Image Quality', icon: <BarChart2 className="w-4 h-4" /> },
    { id: 'security', label: 'Security & Robustness', icon: <ShieldAlert className="w-4 h-4" /> },
    { id: 'about', label: 'About', icon: <Info className="w-4 h-4" /> },
  ];

  const handleNavClick = (tab: NavigationTab) => {
    onSelectTab(tab);
    setMobileMenuOpen(false);
  };

  return (
    <header className="sticky top-0 z-40 h-[72px] bg-white border-b border-[#E2E8F0]">
      <div className="max-w-[1280px] h-full mx-auto px-4 sm:px-6 lg:px-8 flex items-center justify-between">
        {/* Left: Brand Identity */}
        <div className="flex items-center gap-3 sm:gap-3.5 cursor-pointer" onClick={() => handleNavClick('overview')}>
          <Logo size={32} />
          <div className="flex flex-col">
            <div className="flex items-center gap-2">
              <span className="font-bold text-base sm:text-lg tracking-tight text-[#111827]">
                CipherFrame
              </span>
              <StatusBadge variant="teal" size="sm" className="hidden sm:inline-flex">
                Research Prototype
              </StatusBadge>
            </div>
          </div>
        </div>

        {/* Center / Right: Desktop Navigation Links */}
        <nav className="hidden md:flex items-center gap-1">
          {navItems.map((item) => {
            const isActive = activeTab === item.id;
            return (
              <button
                key={item.id}
                onClick={() => handleNavClick(item.id)}
                className={`flex items-center gap-2 px-3 py-1.5 text-xs font-semibold rounded-md transition-colors ${
                  isActive
                    ? 'text-[#0F766E] bg-[#F0FDFA]'
                    : 'text-[#64748B] hover:text-[#111827] hover:bg-[#F8FAFC]'
                }`}
              >
                <span className={isActive ? 'text-[#0F766E]' : 'text-[#94A3B8]'}>
                  {item.icon}
                </span>
                <span>{item.label}</span>
              </button>
            );
          })}
        </nav>

        {/* Right Status (Desktop) */}
        <div className="hidden lg:flex items-center gap-2.5">
          <div className="flex items-center gap-1.5 text-[11px] font-medium text-[#64748B] bg-[#F8FAFC] border border-[#E2E8F0] px-2.5 py-1 rounded-full">
            <Lock className="w-3 h-3 text-[#0F766E]" />
            <span>AES-256-GCM Engine</span>
          </div>
        </div>

        {/* Mobile Hamburger Toggle */}
        <div className="flex md:hidden items-center gap-2">
          <StatusBadge variant="teal" size="sm" className="sm:hidden">
            Prototype
          </StatusBadge>
          <button
            type="button"
            onClick={() => setMobileMenuOpen(!mobileMenuOpen)}
            className="p-2 text-[#64748B] hover:text-[#111827] rounded-lg hover:bg-[#F1F5F9] focus:outline-none"
            aria-label="Toggle menu"
          >
            {mobileMenuOpen ? <X className="w-5 h-5" /> : <Menu className="w-5 h-5" />}
          </button>
        </div>
      </div>

      {/* Mobile Drawer Menu */}
      {mobileMenuOpen && (
        <div className="md:hidden bg-white border-b border-[#E2E8F0] px-4 pt-2 pb-4 shadow-sm animate-in fade-in slide-in-from-top-2 duration-150">
          <div className="flex flex-col gap-1">
            {navItems.map((item) => {
              const isActive = activeTab === item.id;
              return (
                <button
                  key={item.id}
                  onClick={() => handleNavClick(item.id)}
                  className={`flex items-center gap-3 px-3.5 py-2.5 text-sm font-medium rounded-lg transition-colors text-left ${
                    isActive
                      ? 'text-[#0F766E] bg-[#F0FDFA] font-semibold'
                      : 'text-[#475569] hover:bg-[#F8FAFC]'
                  }`}
                >
                  <span className={isActive ? 'text-[#0F766E]' : 'text-[#94A3B8]'}>
                    {item.icon}
                  </span>
                  <span>{item.label}</span>
                </button>
              );
            })}
          </div>
        </div>
      )}
    </header>
  );
};
