'use client';

import React, { useState, useEffect } from 'react';
import { ZoomIn, X } from 'lucide-react';
import RichText from '@/components/RichText';

export interface FigureData {
  src?: string;
  alt?: string;
  caption?: string;
  credit?: string;
  maxWidth?: number;
}

export default function FigureBlock({ data }: { data?: FigureData }) {
  const [zoomed, setZoomed] = useState(false);

  useEffect(() => {
    if (!zoomed) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setZoomed(false);
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [zoomed]);

  if (!data?.src) {
    return process.env.NODE_ENV !== 'production' ? (
      <div className="my-4 font-code text-xs text-slate-400">missing: data.src</div>
    ) : null;
  }

  return (
    <>
      <figure className="my-8 bg-white border-3 border-brand-dark rounded-neo p-4 sm:p-6 shadow-[6px_6px_0px_0px_#330C2F] flex flex-col items-center gap-4">
        <button
          type="button"
          onClick={() => setZoomed(true)}
          aria-label={`Zoom image: ${data.alt || 'figure'}`}
          className="group relative w-full flex justify-center cursor-zoom-in focus:outline-none focus-visible:ring-3 focus-visible:ring-[#7B287D] rounded-neo-sm"
          style={data.maxWidth ? { maxWidth: `${data.maxWidth}px` } : undefined}
        >
          {/* eslint-disable-next-line @next/next/no-img-element */}
          <img
            src={data.src}
            alt={data.alt || ''}
            className="w-full h-auto rounded-neo-sm border-2 border-brand-dark/15 bg-slate-50 object-contain"
          />
          <span className="absolute bottom-2 right-2 px-2 py-1 bg-brand-dark/85 text-white rounded text-[10px] font-black uppercase tracking-widest flex items-center gap-1 opacity-80 group-hover:opacity-100 transition-opacity">
            <ZoomIn className="w-3 h-3" aria-hidden="true" /> Zoom
          </span>
        </button>

        {(data.caption || data.credit) && (
          <figcaption className="w-full text-center space-y-1 border-t-2 border-brand-dark/10 pt-3">
            {data.caption && (
              <div className="text-xs sm:text-sm font-bold text-brand-dark/80 leading-relaxed">
                <RichText text={data.caption} />
              </div>
            )}
            {data.credit && (
              <div className="text-[10px] font-bold uppercase tracking-widest text-brand-dark/45">
                <RichText text={data.credit} />
              </div>
            )}
          </figcaption>
        )}
      </figure>

      {zoomed && (
        <div
          role="dialog"
          aria-modal="true"
          aria-label={data.alt || 'Zoomed figure'}
          onClick={() => setZoomed(false)}
          className="fixed inset-0 z-50 bg-black/80 backdrop-blur-sm flex items-center justify-center p-4 sm:p-8"
        >
          <div
            onClick={(e) => e.stopPropagation()}
            className="relative max-w-5xl w-full max-h-[90vh] bg-white border-3 border-brand-dark rounded-neo p-4 sm:p-6 shadow-[10px_10px_0px_0px_#330C2F] flex flex-col gap-3"
          >
            <button
              type="button"
              onClick={() => setZoomed(false)}
              aria-label="Close zoomed figure"
              className="self-end p-2 bg-brand-dark text-white rounded-neo-sm hover:bg-[#7B287D] transition-colors"
            >
              <X className="w-4 h-4" aria-hidden="true" />
            </button>
            <div className="overflow-auto flex justify-center">
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img
                src={data.src}
                alt={data.alt || ''}
                className="max-h-[72vh] w-auto object-contain"
              />
            </div>
            {data.caption && (
              <div className="text-xs sm:text-sm font-bold text-center text-brand-dark/80">
                <RichText text={data.caption} />
              </div>
            )}
          </div>
        </div>
      )}
    </>
  );
}
