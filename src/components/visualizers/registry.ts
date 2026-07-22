'use client';

import React from 'react';

// Registry type definition
export type VisualizerRegistryType = Record<string, React.FC<any>>;

// We will populate this from the main index to avoid circularity
// or define components here that don't depend on the registry.
export const VisualizerRegistry: VisualizerRegistryType = {};
