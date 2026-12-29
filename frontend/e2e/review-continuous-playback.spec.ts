import { expect, test } from "@playwright/test";

test.use({ browserName: "firefox", actionTimeout: 10000, screenshot: "only-on-failure" });

test("editing keeps the rendered film playing continuously", async ({ page }) => {
  test.setTimeout(120000);
  await page.setViewportSize({ width: 1920, height: 1080 });
  const duplicate = await page.request.post("/api/projects/7c5825e0131149b39354e8133ff2797d/duplicate");
  expect(duplicate.ok(), await duplicate.text()).toBeTruthy();
  const project = await duplicate.json();
  const id: string = project.id;
  const job: string = project.active_job_id;
  const base = `/api/projects/${id}`;
  const review = async () => (await page.request.get(`/api/jobs/${job}/review`)).json();

  let renderState: "none" | "running" | "failed" | "succeeded" = "none";
  try {
    await page.route(new RegExp(`${base}(?:\\?.*)?$`), async (route) => {
      if (route.request().method() !== "GET" || renderState === "none") {
        await route.continue();
        return;
      }
      const response = await route.fetch();
      const data = await response.json();
      if (data.job) {
        data.job.status = renderState === "running" ? "running" : "succeeded";
        data.job.error = renderState === "failed" ? "模擬渲染失敗" : null;
        data.job.message = renderState === "running" ? "重新渲染中" : "重渲染完成";
      }
      if (renderState === "succeeded") data.render_pending = false;
      // Keep the parent application on the review page while the editor observes the render.
      data.status = project.status;
      await route.fulfill({ response, json: data });
    });

    await page.goto(`/#/projects/${id}/review`);
    await expect(page.getByTestId("review-clip-1")).toBeVisible({ timeout: 20000 });
    const master = page.locator(".re-preview > video");
    await expect.poll(async () => master.evaluate((v: HTMLVideoElement) => v.readyState)).toBeGreaterThan(0);

    await page.getByTestId("review-clip-1").click();
    await master.evaluate((v: HTMLVideoElement) => {
      v.muted = true;
      v.loop = true;
      v.currentTime = 1;
      (window as any).__reviewVideo = v;
      (window as any).__reviewEvents = [];
      for (const name of ["pause", "seeking", "emptied", "loadstart"]) {
        v.addEventListener(name, () => (window as any).__reviewEvents.push(name));
      }
    });
    await expect.poll(async () => master.evaluate((v: HTMLVideoElement) => v.seeking)).toBe(false);
    await page.getByTestId("review-play").click();
    await expect.poll(async () => master.evaluate((v: HTMLVideoElement) => !v.paused && v.currentTime > 1.1)).toBe(true);

    const src = await master.getAttribute("src");
    await page.evaluate(() => {
      (window as any).__reviewEvents = [];
    });

    const inspector = page.getByTestId("review-inspector");
    await inspector.locator("select").last().selectOption("dissolve");
    await page.getByTestId("review-mark-replace").click();
    await page.getByTestId("review-comment").fill("播放中修改註解");

    const clip = (await review()).clips[1];
    const endField = page.getByTestId("review-end");
    if (await endField.count()) {
      const nextEnd = Number(clip.timeline_end) + 0.2;
      await endField.fill(nextEnd.toFixed(2));
      await endField.press("Enter");
    } else {
      throw new Error("Missing interval editor");
    }

    await expect(page.getByTestId("review-render-pending")).toHaveText("有修改尚未渲染");
    await page.getByTestId("review-save").click();
    await expect(page.getByTestId("review-page")).toHaveAttribute("data-review-dirty", "0", { timeout: 10000 });
    await expect.poll(async () => (await review()).clips[1].comment).toBe("播放中修改註解");
    expect((await review()).clips[1].transition).toBe("dissolve");

    const state = await master.evaluate((v: HTMLVideoElement) => ({
      same: v === (window as any).__reviewVideo,
      paused: v.paused,
      time: v.currentTime,
      events: (window as any).__reviewEvents as string[],
    }));
    expect(state.same).toBe(true);
    expect(state.paused).toBe(false);
    expect(state.time).toBeGreaterThan(1);
    expect(state.events).toEqual([]);
    await expect(master).toHaveAttribute("src", src!);
    await expect(page.getByTestId("review-edit-preview")).toHaveCount(0);
    await expect(page.getByTestId("review-clip-1").getByTestId("review-pending-marker")).toBeAttached();

    // Saved pending edits still show the rendered film after reloading.
    await page.reload();
    await expect(page.getByTestId("review-clip-1")).toBeVisible({ timeout: 20000 });
    await expect(page.getByTestId("review-render-pending")).toBeVisible();
    await expect(page.getByTestId("review-edit-preview")).toHaveCount(0);
    await expect.poll(async () => master.evaluate((v: HTMLVideoElement) => v.readyState)).toBeGreaterThan(0);

    await page.getByTestId("review-clip-1").click();
    await master.evaluate((v: HTMLVideoElement) => {
      v.muted = true;
      v.loop = true;
      v.currentTime = 2;
    });
    await expect.poll(async () => master.evaluate((v: HTMLVideoElement) => v.currentTime)).toBeCloseTo(2, 1);

    // Explicit material preview returns to the original film position.
    await page.getByTestId("review-preview-selected").click();
    await expect(page.locator(".re-source-preview")).toBeVisible();
    await page.locator(".re-source-preview").getByRole("button", { name: "返回成片" }).click();
    await expect(page.locator(".re-source-preview")).toHaveCount(0);
    await expect.poll(async () => master.evaluate((v: HTMLVideoElement) => v.currentTime)).toBeCloseTo(2, 1);

    await page.route(new RegExp(`${base}/render$`), async (route) => {
      renderState = "running";
      const response = await route.fetch({ url: route.request().url().replace(/\/render$/, ""), method: "GET" });
      const data = await response.json();
      data.job.status = "running";
      data.job.error = null;
      await route.fulfill({ json: data });
    });

    // Failed rerender keeps the previous film and restores the position.
    await page.getByTestId("review-render").click();
    await expect(page).toHaveURL(new RegExp(`/projects/${id}/processing`));
    renderState = "failed";
    await page.goto(`/#/projects/${id}/review`);
    await expect(page.getByTestId("review-clip-1")).toBeVisible({ timeout: 20000 });
    await expect.poll(async () => master.evaluate((v: HTMLVideoElement) => v.readyState)).toBeGreaterThan(0);
    await expect.poll(async () => master.evaluate((v: HTMLVideoElement) => v.currentTime)).toBeGreaterThan(1);
    await expect(page.getByTestId("review-render-pending")).toBeVisible();
    await expect(page.getByTestId("review-edit-preview")).toHaveCount(0);

    // A successful rerender returns to review with the new film at the saved position.
    const beforeRender = await master.getAttribute("src");
    await page.getByTestId("review-render").click();
    await expect(page).toHaveURL(new RegExp(`/projects/${id}/processing`));
    renderState = "succeeded";
    await expect(page).toHaveURL(new RegExp(`/projects/${id}/review`), { timeout: 20000 });
    await expect(page.getByTestId("review-clip-1")).toBeVisible({ timeout: 20000 });
    await expect(master).not.toHaveAttribute("src", beforeRender!, { timeout: 15000 });
    await expect.poll(async () => master.evaluate((v: HTMLVideoElement) => v.readyState)).toBeGreaterThan(0);
    await expect.poll(async () => master.evaluate((v: HTMLVideoElement) => v.currentTime)).toBeGreaterThan(1);
    await expect(page.getByTestId("review-edit-preview")).toHaveCount(0);
  } finally {
    await page.goto("about:blank");
    await page.request.delete(base);
    await page.request.delete(`${base}/permanent`);
  }
});
