import { expect, test, Page } from "@playwright/test";

test.use({ browserName: "firefox", actionTimeout: 10000, screenshot: "only-on-failure" });

async function drag(page: Page, x: number, y: number, dx: number, dy = 0, hold = 0) {
  await page.mouse.move(x, y);
  await page.mouse.down();
  if (hold) await page.waitForTimeout(hold);
  await page.mouse.move(x + dx, y + dy, { steps: 8 });
  await page.mouse.up();
}

test("move lyrics, pan and zoom timeline, preview lyrics and grid", async ({ page }) => {
  test.setTimeout(180000);
  await page.setViewportSize({ width: 1920, height: 1080 });
  const duplicate = await page.request.post("/api/projects/7c5825e0131149b39354e8133ff2797d/duplicate");
  expect(duplicate.ok(), await duplicate.text()).toBeTruthy();
  const project = await duplicate.json();
  const id = project.id;
  const job = project.active_job_id;
  const base = `/api/projects/${id}`;
  const review = async () => (await page.request.get(`/api/jobs/${job}/review`)).json();
  page.on("dialog", (dialog) => dialog.accept());

  try {
    const initial = await review();
    const lines = [
      { start: 0.5, end: 2.0, text: "第一句測試歌詞" },
      { start: 3.0, end: 5.0, text: "第二句測試歌詞" },
      { start: 7.0, end: 9.0, text: "第三句測試歌詞" },
    ];
    const saved = await page.request.put(`${base}/edits`, { data: { lyrics: { lyrics: lines } } });
    expect(saved.ok(), await saved.text()).toBeTruthy();

    await page.goto(`/#/projects/${id}/review`);
    const timeline = page.getByTestId("review-timeline");
    await expect(timeline).toBeVisible({ timeout: 20000 });
    await page.getByTestId("review-fit").click();
    const snap = page.getByTestId("review-snap");
    if ((await snap.getAttribute("aria-pressed")) === "true") await snap.click();

    // Drag the body of a lyric, preserving its duration and respecting neighbors.
    const lyric = page.getByTestId("review-lyric-1");
    let box = (await lyric.boundingBox())!;
    const lane = (await page.getByTestId("review-lyrics").boundingBox())!;
    const pps = lane.width / initial.duration;
    await drag(page, box.x + box.width / 2, box.y + box.height / 2, pps * 0.7);
    await expect.poll(async () => (await review()).lyrics[1].start, { timeout: 10000 }).toBeGreaterThan(3.4);
    let current = await review();
    expect(current.lyrics[1].end - current.lyrics[1].start).toBeCloseTo(2, 2);

    await page.getByTestId("review-undo").click();
    await expect.poll(async () => (await review()).lyrics[1].start, { timeout: 10000 }).toBeCloseTo(3, 2);

    box = (await lyric.boundingBox())!;
    await drag(page, box.x + box.width / 2, box.y + box.height / 2, pps * 4);
    await expect.poll(async () => (await review()).lyrics[1].end, { timeout: 10000 }).toBeCloseTo(7, 1);

    // Plain wheel zooms.
    const content = page.locator(".re-content");
    const beforeWidth = (await content.boundingBox())!.width;
    const clip = (await page.getByTestId("review-clip-1").boundingBox())!;
    await page.mouse.move(clip.x + clip.width / 2, clip.y + clip.height / 2);
    for (let i = 0; i < 8; i++) {
      await page.mouse.wheel(0, -200);
      await page.waitForTimeout(80);
    }
    await expect.poll(async () => (await content.boundingBox())!.width).toBeGreaterThan(beforeWidth * 1.5);

    // Long press on a clip body pans the timeline.
    await timeline.evaluate((node) => {
      node.scrollLeft = (node.scrollWidth - node.clientWidth) / 2;
    });
    const startScroll = await timeline.evaluate((node) => node.scrollLeft);
    const music = (await page.getByTestId("review-music").boundingBox())!;
    const view = (await timeline.boundingBox())!;
    const px = view.x + view.width / 2;
    const py = music.y + music.height / 2;
    await drag(page, px, py, -120, 0, 0);
    expect(Math.abs((await timeline.evaluate((node) => node.scrollLeft)) - startScroll)).toBeLessThan(3);
    await drag(page, px, py, -120, 0, 500);
    await expect.poll(async () => timeline.evaluate((node) => node.scrollLeft)).toBeGreaterThan(startScroll + 90);
    const afterPan = await timeline.evaluate((node) => node.scrollLeft);
    await page.mouse.move(px - 200, py);
    expect(Math.abs((await timeline.evaluate((node) => node.scrollLeft)) - afterPan)).toBeLessThan(3);

    // Grid toggle.
    await expect(page.getByTestId("review-grid")).toHaveCount(0);
    await page.getByTestId("review-grid-toggle").click();
    await expect(page.getByTestId("review-grid")).toBeVisible();

    // Lyric preview and repositioning.
    await page.getByTestId("review-fit").click();
    await page.waitForTimeout(400);
    await page.getByTestId("review-lyric-1").click();
    const previewLyric = page.getByTestId("review-lyric-preview");
    await expect(previewLyric).toHaveText("第二句測試歌詞");
    const lb = (await previewLyric.boundingBox())!;
    await drag(page, lb.x + lb.width / 2, lb.y + lb.height / 2, 40, -150, 500);
    await expect.poll(async () => (await review()).lyrics[1].y ?? null, { timeout: 10000 }).not.toBeNull();
    current = await review();
    expect(current.lyrics[1].y).toBeLessThan(0.8);
    expect(current.lyrics[0].y).toBeCloseTo(current.lyrics[1].y, 4);
    await page.screenshot({ path: "test-results/review-preview-check.png" });

    await page.reload();
    await expect(page.getByTestId("review-grid")).toBeVisible({ timeout: 20000 });
    await page.getByTestId("review-lyric-1").click();
    await expect(previewLyric).toBeVisible();
    await page.getByTestId("review-grid-toggle").click();
    await expect(page.getByTestId("review-grid")).toHaveCount(0);

    // Play through the end and make sure the preview settles.
    const master = page.locator(".re-preview > video");
    await master.evaluate((video: HTMLVideoElement, duration: number) => {
      video.muted = true;
      video.currentTime = Math.max(0, duration - 0.8);
    }, initial.duration);
    await page.getByTestId("review-play").click();
    await page.waitForTimeout(1800);
    const seeks = await page.evaluate(async () => {
      let count = 0;
      const videos = Array.from(document.querySelectorAll(".re-edit-preview video"));
      const listener = () => count++;
      videos.forEach((video) => video.addEventListener("seeking", listener));
      await new Promise((resolve) => setTimeout(resolve, 1500));
      videos.forEach((video) => video.removeEventListener("seeking", listener));
      return { count, videos: videos.length };
    });
    expect(seeks.count).toBeLessThanOrEqual(1);
    await master.evaluate((video: HTMLVideoElement) => video.pause());

    // Switching to the film page and back keeps the film available.
    const workflow = page.getByRole("navigation", { name: "專案流程" });
    await workflow.getByRole("button", { name: /輸出設定/ }).click();
    await expect(page.getByTestId("export-page")).toBeVisible();
    await workflow.getByRole("button", { name: /人工審核/ }).click();
    await expect(timeline).toBeVisible({ timeout: 20000 });
    await expect.poll(async () => master.evaluate((video: HTMLVideoElement) => video.readyState)).toBeGreaterThan(0);
    await expect.poll(async () => (await page.locator(".re-message.error").allTextContents()).join("\n")).toBe("");

    // If the primary film URL fails, load the same film through the project endpoint.
    await page.route(new RegExp(`/api/jobs/${job}/download`), (route) => route.fulfill({ status: 404, body: "" }));
    await page.reload();
    await expect(timeline).toBeVisible({ timeout: 20000 });
    await expect.poll(async () => master.evaluate((video: HTMLVideoElement) => video.currentSrc)).toContain(`${base}/film`);
    await expect.poll(async () => master.evaluate((video: HTMLVideoElement) => video.readyState)).toBeGreaterThan(0);
    await expect(page.locator(".re-message.error")).toHaveCount(0);
  } finally {
    await page.goto("about:blank");
    await page.request.delete(base);
    await page.request.delete(`${base}/permanent`);
  }
});

test("rerender completion opens manual review", async ({ page }) => {
  test.setTimeout(60000);
  const id = "7c5825e0131149b39354e8133ff2797d";
  let active = true;
  await page.route(new RegExp(`/api/projects/${id}(?:\\?.*)?$`), async (route) => {
    if (route.request().method() !== "GET") {
      await route.continue();
      return;
    }
    const response = await route.fetch();
    const data = await response.json();
    if (data.job) {
      data.job.status = active ? "running" : "succeeded";
      data.job.message = active ? "重新渲染中" : "重渲染完成";
      data.job.error = null;
    }
    await route.fulfill({ response, json: data });
  });
  await page.goto(`/#/projects/${id}/processing`);
  await expect(page.getByText("重新渲染中").first()).toBeVisible({ timeout: 20000 });
  active = false;
  await expect(page).toHaveURL(new RegExp(`/projects/${id}/review$`), { timeout: 20000 });
  await page.goto("about:blank");
});
