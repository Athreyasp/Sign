import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

export default defineConfig({
  plugins: [react()],
  optimizeDeps: { exclude: ['onnxruntime-web', '@ffmpeg/ffmpeg', '@ffmpeg/util'] },
  // keep Vite's cache inside the project (D drive)
  cacheDir: 'node_modules/.vite',
  server: { port: 5173 },
});
