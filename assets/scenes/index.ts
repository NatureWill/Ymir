import pushBlock from './push-block.json';
import workstation from './workstation.json';

// The scene files the repository ships, as their JSON states them. A scene is named after its file. The imports
// stay static for the web bundle.
export const sceneFiles: unknown[] = [workstation, pushBlock];
