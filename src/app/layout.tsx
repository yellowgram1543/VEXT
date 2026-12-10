import type { Metadata } from "next";
import { Space_Grotesk, Inter, JetBrains_Mono } from "next/font/google";
import "./globals.css";
import "katex/dist/katex.min.css";
import AuthContext from "@/components/AuthContext";
import ProgressProvider from "@/components/ProgressContext";
import TopNav from "@/components/layout/TopNav";
import Sidebar from "@/components/layout/Sidebar";
import { fetchSanity } from "@/lib/sanity";
import { sidebarHierarchyQuery } from "@/lib/sanity.queries";
import { getCurrentUserId } from '@/lib/auth';
import { prisma } from "@/lib/prisma";
import { getUserStreak } from "@/lib/streak";

const spaceGrotesk = Space_Grotesk({
  variable: "--font-space-grotesk",
  subsets: ["latin"],
  display: "swap",
});

const inter = Inter({
  variable: "--font-inter",
  subsets: ["latin"],
  display: "swap",
});

const jetbrainsMono = JetBrains_Mono({
  variable: "--font-jetbrains-mono",
  subsets: ["latin"],
  display: "swap",
});

export const metadata: Metadata = {
  title: "ML Cognitive Coach",
  description: "A neo-brutalist learning experience for machine learning.",
};

import { Module } from "@/types";
import { getAllModules } from "@/lib/content-loader";

export default async function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  let sanityModules: Module[] = [];
  let progressData: any[] = [];
  let streak = 0;
  let dbUnreachable = false;

  try {
    sanityModules = await fetchSanity<Module[]>(sidebarHierarchyQuery);
  } catch (e) {
    console.error('Error fetching sanity structure:', e);
  }

  try {
    const userId = await getCurrentUserId();
    [progressData, streak] = await Promise.all([
      prisma.progress.findMany({ where: { userId } }),
      getUserStreak(userId),
    ]);
  } catch (e) {
    dbUnreachable = true;
    console.warn('Database unreachable in layout, progress hidden:', e);
  }

  const localModules = getAllModules();
  // Only use local modules for now to remove demo content
  const modules = [...(localModules as any[])];

  return (
    <html
      lang="en"
      suppressHydrationWarning
      className={`${spaceGrotesk.variable} ${inter.variable} ${jetbrainsMono.variable} h-full antialiased`}
    >
      <body 
        className="min-h-full bg-[#F7F7FB] text-[#330C2F] font-body"
        suppressHydrationWarning
      >
        <AuthContext>
          <ProgressProvider modules={modules || []} progressData={progressData || []} streak={streak}>
            <div className="flex min-h-screen">
              <Sidebar modules={modules || []} progress={progressData || []} />
              <TopNav />
              <div className="flex-1 flex flex-col min-w-0 md:ml-[var(--sidebar-width)] transition-[margin] duration-300">
                <main className="flex-1 pt-[var(--topnav-h)] pb-12 overflow-y-auto">
                  <div className="px-[var(--page-pad)]">
                    {dbUnreachable && (
                      <div
                        role="status"
                        className="mb-6 bg-amber-50 border-3 border-amber-600 rounded-neo px-4 py-3 text-xs font-black uppercase tracking-widest text-amber-950 shadow-[4px_4px_0px_0px_#92400e]"
                      >
                        Progress can&apos;t be saved right now — database is unreachable.
                      </div>
                    )}
                    {children}
                  </div>
                </main>
              </div>
            </div>
          </ProgressProvider>
        </AuthContext>
      </body>
    </html>
  );
}
