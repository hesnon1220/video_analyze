import { APIRequestContext, Page, expect, test } from "@playwright/test";
import { existsSync } from "node:fs";
import path from "node:path";

const mediaDir = process.env.E2E_MEDIA_DIR || "/e2e-media";
const video = path.join(mediaDir, "video_00.mp4");
const audio = path.join(mediaDir, "audio.wav");
const lyrics = path.join(mediaDir, "lyrics.txt");

// Firefox supports the H.264/AAC files produced by the renderer.
test.use({ browserName: "firefox" });

async function json(request: APIRequestContext, url: string) {
  const response = await request.get(url);
  expect(response.ok(), `${url}: ${response.status()} ${await response.text()}`).toBeTruthy();
  return response.json();
}

async function cleanup(request: APIRequestContext, id: string) {
  const response = await request.get(`/api/projects/${id}`);
  if (!response.ok()) return;
  let project = await response.json();
  if (project.job && ["uploading", "queued", "running"].includes(project.job.status)) {
    await request.post(`/api/projects/${id}/cancel`);
    for (let i = 0; i < 30; i++) {
      project = await (await request.get(`/api/projects/${id}`)).json();
      if (!project.job || !["uploading", "queued", "running"].includes(project.job.status)) break;
      await new Promise((resolve) => setTimeout(resolve, 1000));
    }
  }
  if (project.status !== "trashed") await request.delete(`/api/projects/${id}`);
  await request.delete(`/api/projects/${id}/permanent`);
}

async function waitFor(page: Page, id: string, check: (project: any) => boolean, timeout = 180000) {
  let latest: any = null;
  await expect
    .poll(
      async () => {
        latest = await json(page.request, `/api/projects/${id}`);
        if (latest.job?.status === "failed") throw new Error(`處理失敗：${latest.job.error || latest.job.message}`);
        return check(latest);
      },
      { timeout, intervals: [1000, 2000] },
    )
    .toBeTruthy();
  return latest;
}

test("real project goes from upload through analysis, editing, and rendering", async ({ page }) => {
  test.skip(!existsSync(video) || !existsSync(audio), "未掛載完整流程測試素材");
  test.setTimeout(420000);
  await page.setViewportSize({ width: 1920, height: 1080 });
  const created: string[] = [];
  const name = `E2E 完整流程 ${Date.now()}`;
  page.on("dialog", (dialog) => dialog.accept());

  try {
    await page.goto("/#/projects");
    await page.getByTestId("project-create").click();
    const dialog = page.getByRole("dialog", { name: "新增專案" });
    await dialog.getByLabel("專案名稱").fill(name);
    await dialog.getByRole("button", { name: "均衡", exact: true }).click();
    const creation = page.waitForResponse(
      (response) => new URL(response.url()).pathname === "/api/projects" && response.request().method() === "POST",
    );
    await dialog.getByRole("button", { name: "建立並進入工作室" }).click();
    const creationResponse = await creation;
    expect(creationResponse.ok(), await creationResponse.text()).toBeTruthy();
    const id: string = (await creationResponse.json()).id;
    created.push(id);
    await expect(page.getByTestId("studio-page")).toBeVisible();

    await page.getByTestId("studio-videos").setInputFiles(video);
    await expect(page.getByTestId("batch-plan")).toContainText("已加入 1 部", { timeout: 30000 });
    await expect(page.getByTestId("studio-audio")).toBeEnabled();
    await page.getByTestId("studio-audio").setInputFiles(audio);
    await expect(page.locator(".studio-files li").filter({ hasText: "audio.wav" })).toBeVisible({ timeout: 30000 });
    if (existsSync(lyrics)) {
      await expect(page.getByTestId("studio-lyrics")).toBeEnabled();
      await page.getByTestId("studio-lyrics").setInputFiles(lyrics);
      await expect(page.locator(".studio-files li").filter({ hasText: "lyrics.txt" })).toBeVisible({ timeout: 30000 });
    }

    const character = page.getByRole("checkbox", { name: "角色選鏡" });
    await expect(character).toBeEnabled();
    if (await character.isChecked()) await character.uncheck();
    await expect.poll(async () => (await json(page.request, `/api/projects/${id}`)).settings.use_character).toBe(false);

    const patch = await page.request.patch(`/api/projects/${id}`, {
      data: {
        settings: {
          ...(await json(page.request, `/api/projects/${id}`)).settings,
          params: {
            ...(await json(page.request, `/api/projects/${id}`)).settings.params,
            render: {
              ...(await json(page.request, `/api/projects/${id}`)).settings.params.render,
              width: 854,
              height: 480,
              preset: "ultrafast",
            },
          },
        },
      },
    });
    expect(patch.ok(), await patch.text()).toBeTruthy();

    await page.reload();
    await expect(page.getByTestId("batch-plan")).toContainText("已加入 1 部");
    await expect(page.getByTestId("studio-analyze")).toBeEnabled();
    await page.getByTestId("studio-analyze").click();
    await waitFor(page, id, (project) => project.analysis_only && project.job?.status === "succeeded");
    await expect(page.getByTestId("materials-page")).toBeVisible({ timeout: 15000 });

    const initialMaterials = await json(page.request, `/api/projects/${id}/materials`);
    expect(initialMaterials.materials.length).toBeGreaterThan(0);
    await expect(page.locator(".material-item").first()).toBeVisible();

    const candidates = initialMaterials.materials.slice(0, 40);
    const materialIndex = candidates.reduce(
      (best: number, item: any, index: number) =>
        item.end_time - item.start_time > candidates[best].end_time - candidates[best].start_time ? index : best,
      0,
    );
    const first = candidates[materialIndex];
    await page.locator(".material-item .material-open").nth(materialIndex).click();
    const startInput = page.getByLabel("入點（秒）");
    const trimmed = Number((first.start_time + 0.1).toFixed(3));
    await startInput.fill(String(trimmed));
    await expect
      .poll(async () => {
        const data = await json(page.request, `/api/projects/${id}/materials`);
        return data.materials[materialIndex].start_time;
      })
      .toBeCloseTo(trimmed, 2);

    await page.getByTestId("materials-apply").click();
    const generated = await waitFor(
      page,
      id,
      (project) => !project.analysis_only && project.job?.status === "succeeded" && project.has_film,
    );
    expect(generated.has_plan).toBeTruthy();
    await expect(page.getByTestId("review-page")).toBeVisible({ timeout: 15000 });
    await expect(page.getByTestId("review-cut-0")).toBeVisible();

    const preview = page.locator('[data-testid="review-page"] video').first();
    await expect.poll(() => preview.evaluate((element: HTMLVideoElement) => element.readyState)).toBeGreaterThanOrEqual(1);
    const box = await preview.boundingBox();
    expect(box?.height || 0).toBeGreaterThanOrEqual(480);

    const before = await json(page.request, `/api/projects/${id}/cuts`);
    expect(before.segments.length).toBeGreaterThan(0);
    const longest = before.segments.reduce(
      (best: any, item: any, index: number) => (item.end - item.start > best.item.end - best.item.start ? { item, index } : best),
      { item: before.segments[0], index: 0 },
    );
    const middle = (longest.item.start + longest.item.end) / 2;
    await preview.evaluate((element: HTMLVideoElement, time) => {
      element.pause();
      element.currentTime = time;
      element.dispatchEvent(new Event("seeked"));
    }, middle);
    await page.getByTestId(`review-cut-${longest.index}`).click();
    await preview.evaluate((element: HTMLVideoElement, time) => {
      element.currentTime = time;
      element.dispatchEvent(new Event("seeked"));
      element.dispatchEvent(new Event("timeupdate"));
    }, middle);
    await page.waitForTimeout(200);
    await page.getByTestId("review-split").click();
    await expect(page.getByTestId(`review-cut-${before.segments.length}`)).toBeVisible();

    await expect
      .poll(async () => (await json(page.request, `/api/projects/${id}/cuts`)).segments.length)
      .toBe(before.segments.length + 1);

    const splitCuts = await json(page.request, `/api/projects/${id}/cuts`);
    expect(splitCuts.segments[longest.index].end).toBeCloseTo(middle, 1);

    await page.getByTestId("review-undo").click();
    await expect
      .poll(async () => (await json(page.request, `/api/projects/${id}/cuts`)).segments.length)
      .toBe(before.segments.length);
    await page.getByTestId("review-redo").click();
    await expect
      .poll(async () => (await json(page.request, `/api/projects/${id}/cuts`)).segments.length)
      .toBe(before.segments.length + 1);

    const replanResponse = page.waitForResponse(
      (response) => response.url().includes(`/api/projects/${id}/replan`) && response.request().method() === "POST",
    );
    await page.getByTestId("review-replan").click();
    const replanned = await replanResponse;
    expect(replanned.ok(), await replanned.text()).toBeTruthy();

    const cuts = await json(page.request, `/api/projects/${id}/cuts`);
    const review = await json(page.request, `/api/jobs/${generated.active_job_id}/review`);
    expect(review.clips.length).toBe(cuts.segments.length);
    cuts.segments.forEach((segment: any, index: number) => {
      expect(review.clips[index].timeline_start).toBeCloseTo(segment.start, 2);
      expect(review.clips[index].timeline_end).toBeCloseTo(segment.end, 2);
    });

    const positions = await page.evaluate(async () => {
      const element = document.querySelector('[data-testid="review-page"] video') as HTMLVideoElement;
      const playhead = document.querySelector('[data-testid="review-playhead"]') as HTMLElement;
      element.muted = true;
      element.currentTime = 0;
      await element.play();
      const values = new Set<string>();
      const started = performance.now();
      await new Promise<void>((resolve) => {
        const tick = () => {
          values.add(playhead.style.transform || playhead.style.left);
          if (performance.now() - started < 1200) requestAnimationFrame(tick);
          else resolve();
        };
        requestAnimationFrame(tick);
      });
      element.pause();
      return values.size;
    });
    expect(positions).toBeGreaterThan(5);

    await page.getByTestId("review-render").click();
    await waitFor(
      page,
      id,
      (project) => project.job?.status === "succeeded" && !project.render_pending && project.job.message === "重渲染完成",
    );

    await page.goto(`/#/projects/${id}/export`);
    await expect(page.getByTestId("export-page")).toBeVisible();
    await page.getByTestId("output-confirm").click();
    await expect(page.getByTestId("confirm-page")).toBeVisible();
    await expect(page.getByTestId("confirm-download")).toBeVisible();
    const film = await page.request.get(`/api/projects/${id}/film`, { headers: { Range: "bytes=0-1023" } });
    expect([200, 206]).toContain(film.status());
    await page.getByRole("button", { name: "確認並完成" }).click();
    await expect.poll(async () => (await json(page.request, `/api/projects/${id}`)).status).toBe("completed");

    await page.getByTestId("nav-projects").click();
    await page.getByLabel("搜尋專案").fill(name);
    const card = page.getByTestId("project-card").filter({ hasText: name });
    await expect(card).toBeVisible();
    await card.getByRole("button", { name: `${name} 的更多操作` }).click();
    await page.getByRole("menuitem", { name: "封存" }).click();
    await expect(card).toHaveCount(0);
    await page.getByRole("tab", { name: "已封存" }).click();
    await expect(card).toBeVisible();
    await card.getByRole("button", { name: `${name} 的更多操作` }).click();
    await page.getByRole("menuitem", { name: "取消封存" }).click();
    await expect(card).toHaveCount(0);

    await page.getByTestId("nav-history").click();
    await expect(page.getByTestId("history-page")).toContainText(name);
    await page.getByTestId("nav-jobs").click();
    await expect(page.getByTestId("progress-page")).toBeVisible();
  } finally {
    for (const id of created) await cleanup(page.request, id);
  }
});
