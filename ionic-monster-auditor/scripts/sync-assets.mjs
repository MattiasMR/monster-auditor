import { syncModelAssets } from './sync-model-assets.mjs';
import { syncRuntimeAssets } from './sync-runtime-assets.mjs';

// Orden único usado antes de iniciar, probar o compilar la aplicación.
await syncRuntimeAssets();
await syncModelAssets();
