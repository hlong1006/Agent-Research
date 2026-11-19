import { defineConfig } from '@playwright/test'

export default defineConfig({
  testDir: './e2e',
  outputDir: '../tmp/playwright-results',
  timeout: 30000,
  use: {
    baseURL: 'http://127.0.0.1:8018',
    browserName: 'chromium',
    channel: process.env.PLAYWRIGHT_CHANNEL || (process.platform === 'win32' ? 'msedge' : undefined),
    headless: true,
    screenshot: 'only-on-failure',
  },
  webServer: process.env.PLAYWRIGHT_EXTERNAL_SERVER ? undefined : {
    command: 'python -m uvicorn bench.fixture_server:app --host 127.0.0.1 --port 8018',
    cwd: '..',
    url: 'http://127.0.0.1:8018/api/config',
    reuseExistingServer: !process.env.CI,
    timeout: 30000,
  },
})
