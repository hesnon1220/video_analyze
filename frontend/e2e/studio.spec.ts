import { expect, test } from "@playwright/test";
import { existsSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const fixtureDir = path.join(path.dirname(fileURLToPath(import.meta.url)), "fixtures");

test("studio shows parameter summary and settings navigation", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByRole("heading", { name: "自動剪歌姬" })).toBeVisible();
  await expect(page.getByTestId("studio-params")).toBeVisible();
  await expect(page.getByTestId("nav-settings")).toBeVisible();
  await expect(page.getByTestId("nav-review")).toBeVisible();
  await expect(page.getByRole("button", { name: "開始自動剪輯" })).toBeVisible();
  await page.getByTestId("nav-jobs").click();
  await expect(page.getByTestId("job-progress")).toBeVisible();
  await expect(page.getByText("目前沒有處理中的工作")).toBeVisible();
});

test("studio splits a large selection into batches", async ({ page }) => {
  const blobFailures: string[] = [];
  page.on("requestfailed", (request) => {
    if (request.url().startsWith("blob:")) blobFailures.push(request.url());
  });
  await page.goto("/");
  await expect(page.getByTestId("studio-params")).toBeVisible();
  const clips = [1, 2, 3, 4, 5].map((index) => path.join(fixtureDir, `clip${index}.mp4`));
  test.skip(!clips.every((clip) => existsSync(clip)), "缺少本機拆批測試影片");
  await page.locator('input[type="file"]').first().setInputFiles(clips);
  await expect(page.getByTestId("batch-plan")).toContainText("將拆成 2 批");
  await expect(page.getByText("第 1 批 · 4 部")).toBeVisible();
  await expect(page.getByText("第 2 批 · 1 部")).toBeVisible();
  expect(blobFailures).toEqual([]);
});

test("settings page shows output defaults and saves them", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByTestId("studio-params")).toBeVisible();
  await expect(page.getByTestId("studio-output")).toContainText("1280×720");
  await page.getByTestId("nav-settings").click();
  await page.getByTestId("settings-tab-output").click();
  await expect(page.getByTestId("param-resolution")).toHaveValue("1280x720");
  await expect(page.getByTestId("param-fps")).toHaveValue("source");
  await expect(page.getByTestId("param-container")).toHaveValue("mp4");
  await expect(page.getByTestId("param-video-codec")).toHaveValue("libx264");
  await expect(page.getByTestId("param-crf")).toHaveValue("18");
  await page.getByTestId("param-resolution").selectOption("1920x1080");
  await page.getByTestId("settings-save").click();
  await expect(page.getByTestId("settings-status")).toContainText("設定已儲存");
  await page.getByTestId("output-defaults").click();
  await expect(page.getByTestId("param-resolution")).toHaveValue("1280x720");
  await page.getByTestId("settings-save").click();
  await expect(page.getByTestId("settings-status")).toContainText("設定已儲存");
});

test("settings page saves editing parameters without exposing a key", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByTestId("studio-params")).toBeVisible();
  await page.getByTestId("nav-settings").click();
  await expect(page.getByTestId("settings-api-key")).toBeVisible();
  const keyInput = page.getByTestId("settings-api-key");
  await expect(keyInput).toHaveAttribute("type", "password");
  await expect(keyInput).toHaveValue("");

  await page.getByTestId("settings-tab-edit").click();
  const hold = page.getByTestId("param-hold-target");
  const original = await hold.inputValue();
  await hold.fill("4.2");
  await page.getByTestId("settings-save").click();
  await expect(page.getByTestId("settings-status")).toContainText("設定已儲存");

  await page.reload();
  await expect(page.getByTestId("studio-params")).toBeVisible();
  await page.getByTestId("nav-settings").click();
  await expect(page.getByTestId("settings-api-key")).toBeVisible();
  await page.getByTestId("settings-tab-edit").click();
  await expect(page.getByTestId("param-hold-target")).toHaveValue("4.2");
  await page.getByTestId("settings-tab-llm").click();
  await expect(page.getByTestId("settings-api-key")).toHaveValue("");
  const body = await page.locator("body").innerText();
  expect(body).not.toContain("secret-test-key");

  await page.getByTestId("settings-tab-edit").click();
  await page.getByTestId("param-hold-target").fill(original || "4");
  await page.getByTestId("settings-save").click();
  await expect(page.getByTestId("settings-status")).toContainText("設定已儲存");
});

test("model template fills Grok endpoint and model", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByTestId("studio-params")).toBeVisible();
  await page.getByTestId("nav-settings").click();
  await expect(page.getByTestId("settings-api-key")).toBeVisible();
  await page.getByTestId("llm-template-grok-4.7").click();
  await expect(page.getByTestId("settings-base-url")).toHaveValue("https://api.x.ai/v1");
  await expect(page.getByTestId("settings-model")).toHaveValue("grok-4.7");
  await expect(page.getByTestId("settings-api-key")).toHaveValue("");
});

test("connection test reports a missing key", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByTestId("studio-params")).toBeVisible();
  await page.getByTestId("nav-settings").click();
  await expect(page.getByTestId("settings-status")).toBeVisible();
  const status = await page.getByTestId("settings-status").innerText();
  test.skip(!status.includes("尚未設定"), "這個環境已經設定 API Key");
  await page.getByTestId("settings-test").click();
  await expect(page.getByTestId("settings-status")).toContainText("尚未設定 API Key");
});

test("settings layout remains usable on a narrow screen", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto("/");
  await expect(page.getByTestId("studio-params")).toBeVisible();
  await page.getByTestId("nav-settings").click();
  await expect(page.getByTestId("settings-base-url")).toBeVisible();
  await expect(page.getByTestId("settings-test")).toBeVisible();
  await page.getByTestId("settings-tab-edit").click();
  await expect(page.getByTestId("param-hold-min")).toBeVisible();
});

test("review page lists finished films without crowding studio", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByTestId("studio-params")).toBeVisible();
  await page.getByTestId("nav-review").click();
  await expect(page.getByTestId("review-page")).toBeVisible();
  await expect(page.getByRole("heading", { name: "人工審核" })).toBeVisible();
  await expect(page.getByTestId("nav-studio")).toBeVisible();
  const timeline = page.getByTestId("review-timeline");
  if (await timeline.count()) {
    await expect(timeline).toBeVisible();
    await expect(page.getByTestId("review-inspector")).toBeVisible();
    await expect(page.getByTestId("review-beats")).toBeVisible();
    await expect(page.getByTestId("review-transitions")).toBeVisible();
    await expect(page.getByTestId("review-beat-edit")).toBeVisible();
    await expect(page.getByTestId("review-zoom")).toBeVisible();
    await expect(page.getByTestId("review-timeline")).toContainText("段落");
    await expect(page.getByTestId("review-timeline")).toContainText("拍點");
    await expect(page.getByTestId("review-timeline")).toContainText("轉場");
    await expect(page.getByTestId("review-timeline")).toContainText("歌詞");
    await expect(page.getByTestId("review-lyrics")).toBeVisible();
    await expect(page.getByTestId("review-ops")).toBeVisible();
    await expect(page.getByTestId("review-followup")).toBeVisible();
    await expect(page.getByTestId("review-finish")).toBeVisible();
    await expect(page.getByTestId("review-save-lyrics")).toBeVisible();
  }
});

test("sidebar can collapse and shows a status list", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByTestId("status-list")).toBeVisible();
  await expect(page.getByTestId("status-list")).toContainText("後端");
  await expect(page.getByTestId("status-list")).toContainText("FFmpeg");
  await page.getByTestId("sidebar-toggle").click();
  await expect(page.getByTestId("status-summary")).toBeVisible();
  await expect(page.getByTestId("nav-studio")).toHaveText("工");
  await page.reload();
  await expect(page.getByTestId("status-summary")).toBeVisible();
  await page.getByTestId("sidebar-toggle").click();
  await expect(page.getByTestId("status-list")).toBeVisible();
});
