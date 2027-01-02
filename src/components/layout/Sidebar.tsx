"use client";

import React, { useState, useEffect, useCallback } from "react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import {
  ChevronDown,
  ChevronRight,
  Book,
  CheckCircle2,
  Lock,
  PanelLeftClose,
  PanelLeftOpen,
  Circle,
  Map,
  CalendarClock,
  BookMarked,
  Sigma,
  StickyNote,
  AlertOctagon,
  Search,
  X,
} from "lucide-react";
import { cn } from "@/lib/utils";
import { StageType } from "@prisma/client";
import { useProgress } from "../ProgressContext";
import { Module } from "@/types";
import {
  getModuleCode,
  getModulePart,
  getModulePartOrder,
  groupModulesByPart,
} from "@/lib/curriculum-parts";

interface ProgressRecord {
  chapterId: string;
  highestStage: StageType;
  completedAt?: Date | string | null;
}

interface SidebarProps {
  modules: Module[];
  progress: ProgressRecord[];
}

const STORAGE_KEY = "vext-sidebar-collapsed";
const IS_DEV = process.env.NODE_ENV !== "production";

function formatChapterLabel(partOrder: number, idx: number, title: string): string {
  if (/^\d+\.\d+/.test(title.trim())) return title;
  return `${partOrder}.${idx + 1} ${title}`;
}

const STUDY_TOOLS = [
  { href: "/map", label: "Skill Map", icon: Map },
  { href: "/review", label: "Review", icon: CalendarClock },
  { href: "/glossary", label: "Glossary", icon: BookMarked },
  { href: "/formulas", label: "Formulas", icon: Sigma },
  { href: "/notes", label: "Notes", icon: StickyNote },
  { href: "/mistakes", label: "Mistakes", icon: AlertOctagon },
  { href: "/search", label: "Search", icon: Search },
];

const Sidebar = ({ modules, progress }: SidebarProps) => {
  const { isChapterLocked, mobileNavOpen, setMobileNavOpen } = useProgress();
  const pathname = usePathname();

  // Desktop (>=1280px) expanded by default; Tablet (768-1279px) collapsed by default
  const [isCollapsed, setIsCollapsed] = useState(false);
  const [isTablet, setIsTablet] = useState(false);
  const [width, setWidth] = useState(280);
  const [isResizing, setIsResizing] = useState(false);
  const [toolsOpen, setToolsOpen] = useState(false);

  // Single-open accordion for Parts (shared between collapsed rail and expanded view).
  // Defaults to the active chapter's Part when viewing a chapter, or all closed otherwise.
  const [expandedPart, setExpandedPart] = useState<string | null>(() => {
    for (const m of modules) {
      const hasActive = (m.chapters || []).some(
        (c) => pathname === `/chapters/${c.slug.current}`
      );
      if (hasActive) return getModulePart(m);
    }
    return null;
  });

  const [expandedModules, setExpandedModules] = useState<Record<string, boolean>>(() => {
    const initial: Record<string, boolean> = {};
    let foundActive = false;
    for (const m of modules) {
      const hasActive = (m.chapters || []).some(
        (c) => pathname === `/chapters/${c.slug.current}`
      );
      if (hasActive) {
        initial[m._id] = true;
        foundActive = true;
      } else {
        initial[m._id] = false;
      }
    }
    if (!foundActive && modules[0]) {
      initial[modules[0]._id] = true;
    }
    return initial;
  });

  // Sync responsive breakpoints & persisted desktop collapse preference
  useEffect(() => {
    const applyViewport = () => {
      const vw = window.innerWidth;
      if (vw < 768) {
        setIsTablet(false);
        document.documentElement.style.setProperty("--sidebar-width", "0px");
      } else if (vw < 1280) {
        setIsTablet(true);
        setIsCollapsed(true);
        document.documentElement.style.setProperty("--sidebar-width", "72px");
      } else {
        setIsTablet(false);
        let saved = false;
        try {
          saved = localStorage.getItem(STORAGE_KEY) === "true";
        } catch {
          saved = false;
        }
        setIsCollapsed(saved);
        document.documentElement.style.setProperty(
          "--sidebar-width",
          saved ? "72px" : `${width}px`
        );
      }
    };

    const timer = window.setTimeout(applyViewport, 0);
    window.addEventListener("resize", applyViewport);
    return () => {
      window.clearTimeout(timer);
      window.removeEventListener("resize", applyViewport);
    };
  }, [width]);

  // Update CSS variable whenever isCollapsed or width changes on desktop/tablet
  useEffect(() => {
    if (typeof window === "undefined") return;
    const vw = window.innerWidth;
    if (vw < 768) {
      document.documentElement.style.setProperty("--sidebar-width", "0px");
    } else if (vw < 1280) {
      document.documentElement.style.setProperty("--sidebar-width", "72px");
    } else {
      document.documentElement.style.setProperty(
        "--sidebar-width",
        isCollapsed ? "72px" : `${width}px`
      );
    }
  }, [isCollapsed, width]);

  // Close mobile drawer on Esc
  useEffect(() => {
    if (!mobileNavOpen) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") setMobileNavOpen(false);
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [mobileNavOpen, setMobileNavOpen]);

  const handleToggleCollapse = useCallback(() => {
    setIsCollapsed((prev) => {
      const next = !prev;
      if (!isTablet) {
        try {
          localStorage.setItem(STORAGE_KEY, String(next));
        } catch {
          // ignore storage errors
        }
      }
      return next;
    });
  }, [isTablet]);

  // Resizing Logic (desktop only, 240-360px)
  const startResizing = (e: React.MouseEvent) => {
    e.preventDefault();
    setIsResizing(true);
  };

  useEffect(() => {
    if (!isResizing) return;
    const resize = (e: MouseEvent) => {
      const newWidth = Math.min(360, Math.max(240, e.clientX));
      setWidth(newWidth);
    };
    const stopResizing = () => setIsResizing(false);

    window.addEventListener("mousemove", resize);
    window.addEventListener("mouseup", stopResizing);
    return () => {
      window.removeEventListener("mousemove", resize);
      window.removeEventListener("mouseup", stopResizing);
    };
  }, [isResizing]);

  const togglePart = (partId: string) => {
    setExpandedPart((prev) => (prev === partId ? null : partId));
  };

  const toggleModule = (id: string, partId?: string) => {
    if (isCollapsed) {
      setIsCollapsed(false);
      if (!isTablet) {
        try {
          localStorage.setItem(STORAGE_KEY, "false");
        } catch {
          // ignore
        }
      }
      if (partId) {
        setExpandedPart(partId);
      }
      setExpandedModules((prev) => ({ ...prev, [id]: true }));
      return;
    }
    setExpandedModules((prev) => ({ ...prev, [id]: !prev[id] }));
  };

  const getChapterStatus = (chapterId: string) => {
    if (isChapterLocked(chapterId)) return "LOCKED";
    const record = progress.find((p) => p.chapterId === chapterId);
    if (record?.completedAt) return "COMPLETED";
    return "ACTIVE";
  };

  const regularModules = modules.filter((m) => !(m as { devOnly?: boolean }).devOnly);
  const partGroups = groupModulesByPart(regularModules);
  const devModules = IS_DEV
    ? modules.filter((m) => (m as { devOnly?: boolean }).devOnly)
    : [];

  const renderModuleBlock = (module: Module) => {
    const chapters = module.chapters || [];
    const completedCount = chapters.filter(
      (c) => getChapterStatus(c._id) === "COMPLETED"
    ).length;
    const code = getModuleCode(module);
    const partId = getModulePart(module);
    const partOrder = getModulePartOrder(module);
    const isExpanded = Boolean(expandedModules[module._id]);

    if (isCollapsed && !mobileNavOpen) {
      return (
        <button
          key={module._id}
          type="button"
          onClick={() => toggleModule(module._id, partId)}
          title={`${code} · ${module.title} (${completedCount}/${chapters.length})`}
          className="w-9 h-9 mx-auto rounded-neo border-2 border-brand-dark bg-white/85 hover:bg-white text-brand-dark font-heading font-black text-[11px] flex items-center justify-center shadow-[1px_1px_0px_0px_#330C2F] transition-colors shrink-0"
        >
          {code}
        </button>
      );
    }

    return (
      <div key={module._id} className="flex flex-col gap-1">
        <button
          type="button"
          onClick={() => toggleModule(module._id, partId)}
          className="flex items-center justify-between w-full min-h-[44px] text-left font-heading font-black text-brand-dark py-2 px-2 hover:bg-white/25 rounded-lg transition-colors gap-2"
        >
          <span className="flex items-center gap-1.5 min-w-0">
            {isExpanded ? (
              <ChevronDown className="w-4 h-4 shrink-0" />
            ) : (
              <ChevronRight className="w-4 h-4 shrink-0" />
            )}
            <span className="text-xs leading-snug line-clamp-2">
              {code} · {module.title}
            </span>
          </span>
          <span className="text-xs font-mono font-bold text-brand-dark/70 shrink-0 bg-white/40 px-1.5 py-0.5 rounded">
            {completedCount}/{chapters.length}
          </span>
        </button>

        {isExpanded && (
          <div className="flex flex-col gap-1 pl-4">
            {chapters.map((chapter, idx) => {
              const href = `/chapters/${chapter.slug.current}`;
              const isActive = pathname === href;
              const status = getChapterStatus(chapter._id);
              const label = formatChapterLabel(partOrder, idx, chapter.title);

              return (
                <Link
                  key={chapter._id}
                  href={status === "LOCKED" ? "#" : href}
                  onClick={(e) => {
                    if (status === "LOCKED") {
                      e.preventDefault();
                      return;
                    }
                    setMobileNavOpen(false);
                  }}
                  title={chapter.title}
                  className={cn(
                    "font-body text-[13px] min-h-[44px] rounded-lg border-2 border-transparent transition-all flex items-center justify-between gap-2 px-3 py-2 w-full",
                    isActive
                      ? "bg-[#7B287D] text-white border-brand-dark shadow-[2px_2px_0px_0px_#330C2F]"
                      : status === "LOCKED"
                        ? "text-brand-dark/35 cursor-not-allowed"
                        : "text-brand-dark/85 hover:bg-white/40 hover:text-brand-dark"
                  )}
                >
                  <span className="line-clamp-2 leading-snug">{label}</span>
                  {status === "COMPLETED" ? (
                    <CheckCircle2
                      className={cn(
                        "w-4 h-4 shrink-0",
                        isActive ? "text-white" : "text-accent-purple"
                      )}
                      aria-label="Completed"
                    />
                  ) : status === "ACTIVE" ? (
                    <Circle
                      className={cn(
                        "w-3.5 h-3.5 shrink-0 fill-current",
                        isActive ? "text-white" : "text-green-600"
                      )}
                      aria-label="In progress"
                    />
                  ) : (
                    <Lock
                      className="w-4 h-4 shrink-0 text-brand-dark/35"
                      aria-label="Locked"
                    />
                  )}
                </Link>
              );
            })}
          </div>
        )}
      </div>
    );
  };

  // Effective expanded state: mobile drawer is always full-width when open;
  // tablet/desktop respects isCollapsed
  const effectiveCollapsed = mobileNavOpen ? false : isCollapsed;
  const sidebarWidthPx = effectiveCollapsed ? "72px" : `${width}px`;

  return (
    <>
      {/* Mobile backdrop overlay */}
      {mobileNavOpen && (
        <div
          aria-hidden="true"
          onClick={() => setMobileNavOpen(false)}
          className="fixed inset-0 bg-brand-dark/40 z-40 md:hidden"
        />
      )}

      <aside
        aria-label="Course navigation"
        className={cn(
          "bg-[#A7C7E7] border-r-3 border-brand-dark h-screen fixed left-0 top-0 flex flex-col z-50 overflow-hidden",
          !isResizing && "transition-[width,transform] duration-300",
          mobileNavOpen
            ? "translate-x-0"
            : "-translate-x-full md:translate-x-0"
        )}
        style={{ width: mobileNavOpen ? "280px" : sidebarWidthPx }}
      >
        {/* Resizer Handle (desktop expanded only) */}
        {!effectiveCollapsed && !isTablet && (
          <div
            onMouseDown={startResizing}
            className="hidden md:block absolute top-0 right-0 w-1.5 h-full cursor-col-resize hover:bg-brand-dark/20 transition-colors z-[60]"
          />
        )}

        {/* Top Section */}
        <header
          className={cn(
            "border-b-3 border-brand-dark flex items-center justify-between bg-white/10 shrink-0 h-[var(--topnav-h)]",
            effectiveCollapsed ? "px-3 justify-center" : "px-5"
          )}
        >
          {!effectiveCollapsed && (
            <Link
              href="/"
              onClick={() => setMobileNavOpen(false)}
              className="flex items-center gap-2 min-w-0"
            >
              <Book className="w-5 h-5 text-brand-dark shrink-0" />
              <span className="font-heading text-lg leading-tight text-brand-dark font-black tracking-tighter uppercase whitespace-nowrap">
                AI/ML Tutor
              </span>
            </Link>
          )}

          {/* Mobile close button */}
          <button
            type="button"
            onClick={() => setMobileNavOpen(false)}
            aria-label="Close navigation menu"
            className="md:hidden min-w-[44px] min-h-[44px] flex items-center justify-center hover:bg-white/25 rounded-lg text-brand-dark"
          >
            <X className="w-5 h-5" />
          </button>

          {/* Desktop/Tablet collapse button */}
          <button
            type="button"
            onClick={handleToggleCollapse}
            aria-label={effectiveCollapsed ? "Expand sidebar" : "Collapse sidebar"}
            className="hidden md:flex min-w-[44px] min-h-[44px] items-center justify-center hover:bg-white/25 rounded-lg transition-colors text-brand-dark"
          >
            {effectiveCollapsed ? (
              <PanelLeftOpen className="w-5 h-5" />
            ) : (
              <PanelLeftClose className="w-5 h-5" />
            )}
          </button>
        </header>

        {/* Navigation Section */}
        <nav className="flex-grow p-3 flex flex-col gap-3 overflow-y-auto overflow-x-hidden">
          {effectiveCollapsed ? (
            partGroups.map((group) => {
              const isPartOpen = expandedPart === group.part.id;
              return (
                <div key={group.part.id} className="flex flex-col items-center gap-1.5">
                  <button
                    type="button"
                    onClick={() => togglePart(group.part.id)}
                    aria-expanded={isPartOpen}
                    aria-label={`${group.part.label}: ${group.part.title}`}
                    title={`${group.part.label} · ${group.part.title} (${group.modules.length} module${group.modules.length === 1 ? "" : "s"})`}
                    className={cn(
                      "w-11 h-11 mx-auto rounded-neo border-2 border-brand-dark font-heading font-black text-sm flex items-center justify-center shadow-[2px_2px_0px_0px_#330C2F] transition-colors shrink-0",
                      isPartOpen
                        ? "bg-[#7B287D] text-white"
                        : "bg-white/75 hover:bg-white text-brand-dark"
                    )}
                  >
                    {group.part.id}
                  </button>
                  {isPartOpen && (
                    <div className="flex flex-col gap-1.5 py-1.5 px-1 rounded-neo bg-white/25 border border-brand-dark/15">
                      {group.modules.map(renderModuleBlock)}
                    </div>
                  )}
                </div>
              );
            })
          ) : (
            partGroups.map((group) => {
              const isPartOpen = expandedPart === group.part.id;
              return (
                <div
                  key={group.part.id}
                  className="flex flex-col gap-1 rounded-neo border-2 border-brand-dark/15 bg-white/15 p-1.5"
                >
                  <button
                    type="button"
                    onClick={() => togglePart(group.part.id)}
                    aria-expanded={isPartOpen}
                    className="flex items-center justify-between w-full px-2 py-1.5 rounded-lg text-left hover:bg-white/30 transition-colors gap-2"
                  >
                    <span className="flex items-center gap-1.5 min-w-0">
                      {isPartOpen ? (
                        <ChevronDown className="w-3.5 h-3.5 shrink-0 text-brand-dark/70" />
                      ) : (
                        <ChevronRight className="w-3.5 h-3.5 shrink-0 text-brand-dark/70" />
                      )}
                      <span className="text-[11px] font-black uppercase tracking-[0.1em] text-brand-dark/80 truncate">
                        {group.part.label} · {group.part.title}
                      </span>
                    </span>
                    <span className="text-[11px] font-mono font-bold text-brand-dark/60 shrink-0">
                      {group.modules.length}
                    </span>
                  </button>
                  {isPartOpen && (
                    <div className="flex flex-col gap-1 pl-1">
                      {group.modules.map(renderModuleBlock)}
                    </div>
                  )}
                </div>
              );
            })
          )}

          {devModules.length > 0 && (
            <div className="pt-2 mt-2 border-t-2 border-brand-dark/15 flex flex-col gap-2">
              {!effectiveCollapsed && (
                <span className="px-2 text-xs font-black uppercase tracking-[0.12em] text-brand-dark/50">
                  Dev
                </span>
              )}
              {devModules.map(renderModuleBlock)}
            </div>
          )}
        </nav>

        {/* Bottom Section: Collapsible Study Tools (<= 56px when collapsed) */}
        <footer
          className={cn(
            "border-t-3 border-brand-dark mt-auto bg-white/25 shrink-0",
            effectiveCollapsed ? "p-2 flex flex-col items-center gap-1" : "px-3 py-1.5"
          )}
        >
          {effectiveCollapsed ? (
            <Link
              href="/search"
              title="Study tools & Search"
              className="w-11 h-11 rounded-neo border-2 border-brand-dark bg-white text-brand-dark hover:bg-[#F1D6FF] flex items-center justify-center"
            >
              <Search className="w-4 h-4" />
            </Link>
          ) : (
            <>
              <button
                type="button"
                onClick={() => setToolsOpen((v) => !v)}
                aria-expanded={toolsOpen}
                className="w-full min-h-[40px] flex items-center justify-between px-1 text-xs font-black uppercase tracking-[0.12em] text-brand-dark/70 hover:text-brand-dark"
              >
                <span>Study tools</span>
                <ChevronDown
                  className={cn(
                    "w-4 h-4 transition-transform",
                    toolsOpen && "rotate-180"
                  )}
                />
              </button>
              {toolsOpen && (
                <div className="flex items-center justify-between gap-1 pt-1 pb-2">
                  {STUDY_TOOLS.map((tool) => {
                    const Icon = tool.icon;
                    const active = pathname === tool.href;
                    return (
                      <Link
                        key={tool.href}
                        href={tool.href}
                        onClick={() => setMobileNavOpen(false)}
                        title={tool.label}
                        aria-label={tool.label}
                        className={cn(
                          "w-9 h-9 rounded-neo border-2 border-brand-dark flex items-center justify-center transition-colors shrink-0",
                          active
                            ? "bg-[#7B287D] text-white"
                            : "bg-white text-brand-dark hover:bg-[#F1D6FF]"
                        )}
                      >
                        <Icon className="w-4 h-4" />
                      </Link>
                    );
                  })}
                </div>
              )}
            </>
          )}
        </footer>
      </aside>
    </>
  );
};

export default Sidebar;
