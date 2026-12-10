'use client';

import React from 'react';
import { AlertTriangle } from 'lucide-react';
import { VisualizerRegistry } from './registry';

// Components from same directory
import GraphVisualizer from './GraphVisualizer';
import PipelineVisualizer from './PipelineVisualizer';
import InterpreterVisualizer from './InterpreterVisualizer';
import Comparator from './Comparator';
import Simulator from './Simulator';
import Playground from './Playground';
import SandboxVisualizer from './SandboxVisualizer';
import GeometryVisualizer from './GeometryVisualizer';
import GridVisualizer from './GridVisualizer';
import MatrixTransformVisualizer from './MatrixTransformVisualizer';
import RowReductionVisualizer from './RowReductionVisualizer';
import UnitBallVisualizer from './UnitBallVisualizer';
import EigenExplorerVisualizer from './EigenExplorerVisualizer';
import FunctionPlotVisualizer from './FunctionPlotVisualizer';
import GradientFieldVisualizer from './GradientFieldVisualizer';
import ComputationGraphVisualizer from './ComputationGraphVisualizer';
import BayesBoxVisualizer from './BayesBoxVisualizer';
import DistributionLabVisualizer from './DistributionLabVisualizer';
import ConstraintPlotVisualizer from './ConstraintPlotVisualizer';
import OptimizerRaceVisualizer from './OptimizerRaceVisualizer';
import ScatterFitVisualizer from './ScatterFitVisualizer';
import FitLabVisualizer from './FitLabVisualizer';
import ThresholdSliderVisualizer from './ThresholdSliderVisualizer';
import BoundaryPainterVisualizer from './BoundaryPainterVisualizer';
import TreeViewerVisualizer from './TreeViewerVisualizer';
import ClusterAnimatorVisualizer from './ClusterAnimatorVisualizer';
import NnPlaygroundVisualizer from './NnPlaygroundVisualizer';
import ConvStepperVisualizer from './ConvStepperVisualizer';
import UnrollViewerVisualizer from './UnrollViewerVisualizer';
import AttentionViewerVisualizer from './AttentionViewerVisualizer';
import TensorShapeVisualizer from './TensorShapeVisualizer';

// Components from parent directory
import MLVisualizer from '../MLVisualizer';
import ProbabilityVisualizer from '../ProbabilityVisualizer';

// Register all components to the shared registry
VisualizerRegistry['geometry'] = (props: any) => <GeometryVisualizer {...props} />;
VisualizerRegistry['boundary'] = (props: any) => <MLVisualizer {...props} type="boundary" />;
VisualizerRegistry['graph'] = (props: any) => <GraphVisualizer {...props} />;
VisualizerRegistry['grid'] = (props: any) => <GridVisualizer {...props} />;
VisualizerRegistry['simulator'] = (props: any) => <Simulator {...props} />;
VisualizerRegistry['interpreter'] = (props: any) => <InterpreterVisualizer {...props} />;
VisualizerRegistry['pipeline'] = (props: any) => <PipelineVisualizer {...props} />;
VisualizerRegistry['comparator'] = (props: any) => <Comparator {...props} />;
VisualizerRegistry['playground'] = (props: any) => <Playground {...props} />;
VisualizerRegistry['sandbox'] = (props: any) => <SandboxVisualizer {...props} />;
VisualizerRegistry['probability'] = (props: any) => <ProbabilityVisualizer {...props} />;
VisualizerRegistry['loss'] = (props: any) => <MLVisualizer {...props} type="loss" />;
VisualizerRegistry['distribution'] = (props: any) => <MLVisualizer {...props} type="distribution" />;
VisualizerRegistry['matrix-transform'] = (props: any) => <MatrixTransformVisualizer {...props} />;
VisualizerRegistry['row-reduction'] = (props: any) => <RowReductionVisualizer {...props} />;
VisualizerRegistry['unit-ball'] = (props: any) => <UnitBallVisualizer {...props} />;
VisualizerRegistry['eigen-explorer'] = (props: any) => <EigenExplorerVisualizer {...props} />;
VisualizerRegistry['function-plot'] = (props: any) => <FunctionPlotVisualizer {...props} />;
VisualizerRegistry['gradient-field'] = (props: any) => <GradientFieldVisualizer {...props} />;
VisualizerRegistry['computation-graph'] = (props: any) => <ComputationGraphVisualizer {...props} />;
VisualizerRegistry['bayes-box'] = (props: any) => <BayesBoxVisualizer {...props} />;
VisualizerRegistry['distribution-lab'] = (props: any) => <DistributionLabVisualizer {...props} />;
VisualizerRegistry['constraint-plot'] = (props: any) => <ConstraintPlotVisualizer {...props} />;
VisualizerRegistry['optimizer-race'] = (props: any) => <OptimizerRaceVisualizer {...props} />;
VisualizerRegistry['scatter-fit'] = (props: any) => <ScatterFitVisualizer {...props} />;
VisualizerRegistry['fit-lab'] = (props: any) => <FitLabVisualizer {...props} />;
VisualizerRegistry['threshold-slider'] = (props: any) => <ThresholdSliderVisualizer {...props} />;
VisualizerRegistry['boundary-painter'] = (props: any) => <BoundaryPainterVisualizer {...props} />;
VisualizerRegistry['tree-viewer'] = (props: any) => <TreeViewerVisualizer {...props} />;
VisualizerRegistry['cluster-animator'] = (props: any) => <ClusterAnimatorVisualizer {...props} />;
VisualizerRegistry['nn-playground'] = (props: any) => <NnPlaygroundVisualizer {...props} />;
VisualizerRegistry['conv-stepper'] = (props: any) => <ConvStepperVisualizer {...props} />;
VisualizerRegistry['unroll-viewer'] = (props: any) => <UnrollViewerVisualizer {...props} />;
VisualizerRegistry['attention-viewer'] = (props: any) => <AttentionViewerVisualizer {...props} />;
VisualizerRegistry['tensor-shape'] = (props: any) => <TensorShapeVisualizer {...props} />;

export { VisualizerRegistry };

export interface VisualizerProps {
  name: string;
  data: any;
  title?: string;
  className?: string;
  blockId?: string;
  chapterId?: string;
}

export default function Visualizer({
  name,
  data,
  title,
  className,
  blockId,
  chapterId,
}: VisualizerProps) {
  const VisualizerComponent = VisualizerRegistry[name];

  if (!VisualizerComponent) {
    return (
      <div className="p-8 bg-slate-50 border-2 border-dashed border-slate-200 rounded-neo flex flex-col items-center justify-center text-slate-400 gap-2">
        <AlertTriangle className="w-8 h-8 opacity-20" />
        <p className="text-[10px] font-black uppercase tracking-widest text-center">Broken Lens: {name || 'Unknown'}</p>
        <span className="text-[8px] opacity-60">Lens hardware not found in registry.</span>
      </div>
    );
  }

  return (
    <VisualizerComponent
      data={data}
      title={title}
      className={className}
      blockId={blockId}
      chapterId={chapterId}
    />
  );
}
