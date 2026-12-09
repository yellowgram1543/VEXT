import { notFound } from 'next/navigation';

/**
 * Debug routes (/debug/*) are only available outside production.
 */
export default function DebugLayout({ children }: { children: React.ReactNode }) {
  if (process.env.NODE_ENV === 'production') {
    notFound();
  }
  return <>{children}</>;
}
