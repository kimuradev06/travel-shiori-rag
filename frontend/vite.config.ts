import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// 開発サーバー起動時（npm run dev）に /api と /health を FastAPI へ転送します
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      "/api": {
        target: "http://127.0.0.1:8000",
        changeOrigin: true,
      },
      "/health": {
        target: "http://127.0.0.1:8000",
        changeOrigin: true,
      },
    },
  },
});
