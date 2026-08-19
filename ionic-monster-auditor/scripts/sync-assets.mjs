import { syncModelAssets } from './sync-model-assets.mjs';
import { syncRuntimeAssets } from './sync-runtime-assets.mjs';

await syncRuntimeAssets();
await syncModelAssets();
