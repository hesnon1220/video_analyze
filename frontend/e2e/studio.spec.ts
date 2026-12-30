import { Page, expect, test } from "@playwright/test";
import { existsSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const fixtureDir = path.join(path.dirname(fileURLToPath(import.meta.url)), "fixtures");

test.beforeEach(async ({ page }) => {
  const projects: any[] = [];
  await page.route(/\/api\/projects(?:[/?]|$)/, async (route) => {
    const request = route.request();
    const pathName = new URL(request.url()).pathname;
    if (pathName === "/api/projects" && request.method() === "GET") {
      return route.fulfill({ json: { projects } });
    }
    if (pathName === "/api/projects" && request.method() === "POST") {
      const body = request.postDataJSON();
      const project = {
        id: String(projects.length + 1).padStart(32, "a"),
        name: body.name,
        status: "draft",
        edit_mode: body.edit_mode,
        active_job_id: null,
        job_ids: [],
        inputs: { videos: [], audio: null, lyrics: null },
        settings: {
          beats_per_cut: 0,
          use_character: true,
          use_vocals: false,
          params: { render: { width: 1280, height: 720, fps: "source" } },
        },
        editor_state: {},
        revision: 1,
        created_at: new Date().toISOString(),
        updated_at: new Date().toISOString(),
        job: null,
        jobs: [],
        has_materials: false,
        has_plan: false,
        has_film: false,
        history: [],
      };
      projects.push(project);
      return route.fulfill({ json: project });
    }
    const index = projects.findIndex((item) => pathName.startsWith(`/api/projects/${item.id}`));
    if (index < 0) return route.fulfill({ status: 404, json: { detail: "找不到專案" } });
    const project = projects[index];
    if (pathName.endsWith("/inputs") && request.method() === "POST") {
      const videoIndex = project.inputs.videos.length;
      project.inputs.videos.push({
        name: `video_${videoIndex}.mp4`,
        original_name: `clip${videoIndex + 1}.mp4`,
        bytes: 1000,
        duration: 10,
      });
    } else if (request.method() === "PATCH") {
      projects[index] = { ...project, ...request.postDataJSON() };
    }
    return route.fulfill({ json: projects[index] });
  });
});

async function openStudio(page: Page, name = "E2E 專案", mode?: string) {
  await page.goto("/#/projects");
  await page.getByTestId("project-create").click();
  const dialog = page.getByRole("dialog", { name: "新增專案" });
  await dialog.getByLabel("專案名稱").fill(name);
  if (mode) await dialog.getByRole("button", { name: mode, exact: true }).click();
  await dialog.getByRole("button", { name: "建立並進入工作室" }).click();
  await expect(page.getByTestId("studio-page")).toBeVisible();
}

test("studio shows parameter summary and settings navigation", async ({ page }) => {
  await openStudio(page);
  await expect(page.getByRole("heading", { name: "自動剪歌姬" })).toBeVisible();
  await expect(page.getByTestId("studio-params")).toBeVisible();
  await expect(page.getByTestId("nav-settings")).toBeVisible();
  await expect(page.getByTestId("nav-review")).toBeVisible();
  await expect(page.getByRole("button", { name: "開始自動剪輯" })).toBeVisible();
  await page.getByTestId("nav-jobs").click();
  await expect(page.getByTestId("progress-page")).toBeVisible();
  await expect(page.getByText("目前沒有處理中的工作")).toBeVisible();
});

test("studio splits a large selection into batches", async ({ page }) => {
  const blobFailures: string[] = [];
  page.on("requestfailed", (request) => {
    if (request.url().startsWith("blob:")) blobFailures.push(request.url());
  });
  await openStudio(page);
  await expect(page.getByTestId("studio-params")).toBeVisible();
  const clips = [1, 2, 3, 4, 5].map((index) => path.join(fixtureDir, `clip${index}.mp4`));
  test.skip(!clips.every((clip) => existsSync(clip)), "缺少本機拆批測試影片");
  await page.getByTestId("studio-videos").setInputFiles(clips);
  await expect(page.getByTestId("batch-plan")).toContainText("將拆成 2 批");
  await expect(page.getByText("第 1 批 · 4 部")).toBeVisible();
  await expect(page.getByText("第 2 批 · 1 部")).toBeVisible();
  expect(blobFailures).toEqual([]);
});

test("settings page shows output defaults and saves them", async ({ page }) => {
  await openStudio(page);
  await expect(page.getByTestId("studio-output")).toContainText("1280×720");
  await page.getByTestId("nav-settings").click();
  await page.getByTestId("settings-tab-output").click();
  await expect(page.getByTestId("param-resolution")).toHaveValue("1280x720");
  await expect(page.getByTestId("param-fps")).toHaveValue("source");
  await expect(page.getByTestId("param-container")).toHaveValue("mp4");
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
  await openStudio(page);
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
  await expect(page.getByTestId("settings-api-key")).toBeVisible();
  await page.getByTestId("settings-tab-edit").click();
  await expect(page.getByTestId("param-hold-target")).toHaveValue("4.2");
  await page.getByTestId("settings-tab-llm").click();
  await expect(page.getByTestId("settings-api-key")).toHaveValue("");
  const body = await page.locator("body").innerText();
  expect(body).not.toContain("secret-test-key");

  await page.getByTestId("settings-tab-edit").click();
  await expect(page.getByTestId("param-hold-target")).toBeVisible();
  await page.getByTestId("param-hold-target").fill(original || "4");
  await page.getByTestId("settings-save").click();
  await expect(page.getByTestId("settings-status")).toContainText("設定已儲存");
});

test("model template fills Grok endpoint and model", async ({ page }) => {
  await openStudio(page);
  await page.getByTestId("nav-settings").click();
  await expect(page.getByTestId("settings-api-key")).toBeVisible();
  await page.getByTestId("llm-template-grok-4.7").click();
  await expect(page.getByTestId("settings-base-url")).toHaveValue("https://api.x.ai/v1");
  await expect(page.getByTestId("settings-model")).toHaveValue("grok-4.7");
  await expect(page.getByTestId("settings-api-key")).toHaveValue("");
});

test("connection test reports a missing key", async ({ page }) => {
  await openStudio(page);
  await page.getByTestId("nav-settings").click();
  await expect(page.getByTestId("settings-status")).toBeVisible();
  const status = await page.getByTestId("settings-status").innerText();
  test.skip(!status.includes("尚未設定"), "這個環境已經設定 API Key");
  await page.getByTestId("settings-test").click();
  await expect(page.getByTestId("settings-status")).toContainText("尚未設定 API Key");
});

test("settings layout remains usable on a narrow screen", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await openStudio(page);
  await page.getByTestId("nav-settings").click();
  await expect(page.getByTestId("settings-base-url")).toBeVisible();
  await expect(page.getByTestId("settings-test")).toBeVisible();
  await page.getByTestId("settings-tab-edit").click();
  await expect(page.getByTestId("param-hold-target")).toBeVisible();
  await expect(page.getByTestId("param-hold-min")).toBeVisible();
});

test("project management keeps separate projects", async ({ page }) => {
  await openStudio(page, "第一個專案", "快切");
  await expect(page.getByTestId("nav-review")).toBeDisabled();
  await openStudio(page, "第二個專案", "抒情");
  await page.getByTestId("nav-projects").click();
  await expect(page.getByTestId("project-card")).toHaveCount(2);
  const first = page.getByTestId("project-card").filter({ hasText: "第一個專案" });
  await expect(first).toContainText("快切");
  await first.getByRole("button", { name: "開啟", exact: true }).click();
  await expect(page.getByTestId("studio-page")).toBeVisible();
  await expect(page.locator(".style-chip.active")).toHaveText("快切");
  await page.getByTestId("nav-history").click();
  await expect(page.getByTestId("history-page")).toBeVisible();
});

test("sidebar can collapse and shows a status list", async ({ page }) => {
  await page.goto("/");
  await page.getByTestId("status-summary").click();
  await expect(page.getByTestId("status-list")).toBeVisible();
  await expect(page.getByTestId("status-list")).toContainText("後端");
  await expect(page.getByTestId("status-list")).toContainText("FFmpeg");
  await expect(page.getByTestId("status-list")).toContainText("人物偵測");
  await expect(page.getByTestId("status-list")).toContainText("人聲分離");
  await page.getByTestId("sidebar-toggle").click();
  await expect(page.getByTestId("status-summary")).toBeVisible();
  await expect(page.getByTestId("nav-projects")).toHaveAttribute("aria-label", "專案管理");
  await expect(page.getByTestId("nav-projects")).toContainText("📁");
  await page.reload();
  await expect(page.getByTestId("sidebar-toggle")).toHaveAttribute("aria-expanded", "false");
  await page.getByTestId("sidebar-toggle").click();
  await expect(page.getByTestId("sidebar-toggle")).toHaveAttribute("aria-expanded", "true");
});
