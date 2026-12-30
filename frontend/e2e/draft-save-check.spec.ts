import { expect, test } from "@playwright/test";

test.use({ browserName: "firefox", actionTimeout: 10000, screenshot: "only-on-failure" });

test("save draft edits and locate segments that prevent rendering", async ({ page }) => {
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
    const initialCuts = (await (await page.request.get(`${base}/cuts`)).json()).segments;
    const segments = Array.from({ length: 6 }, (_, index) => ({
      ...initialCuts[0],
      id: `seg_${String(index + 1).padStart(3, "0")}`,
      start: index * 2,
      end: (index + 1) * 2,
      origin: "manual",
      locked: false,
      preferred_video_id: null,
      preferred_scene_id: null,
    }));
    expect((await page.request.put(`${base}/cuts`, { data: { segments } })).ok()).toBeTruthy();
    const replanned = await page.request.post(`${base}/replan`, { data: { mode: "cuts", render: false } });
    expect(replanned.ok(), await replanned.text()).toBeTruthy();

    const initial = await review();
    const clip = initial.clips[1];
    const saved = await page.request.put(`${base}/edits`, {
      data: { clips: [{ index: 1, source_start: clip.source_start, source_duration: 0.5 }] },
    });
    expect(saved.ok(), await saved.text()).toBeTruthy();

    await page.goto(`/#/projects/${id}/review`);
    await expect(page.getByTestId("review-clip-1")).toBeVisible({ timeout: 20000 });
    await page.getByTestId("review-clip-1").click();
    await page.getByTestId("review-inspector").locator("select").last().selectOption("dissolve");
    await page.getByTestId("review-save").click();
    await expect(page.getByTestId("review-page")).toHaveAttribute("data-review-dirty", "0", { timeout: 10000 });
    await expect(page.getByText(/保存失敗/)).toHaveCount(0);

    await page.reload();
    await expect(page.getByTestId("review-clip-1")).toBeVisible({ timeout: 20000 });
    const persisted = await review();
    expect(persisted.clips[1].transition).toBe("dissolve");
    expect(persisted.clips[1].source_duration).toBe(0.5);

    await page.goto(`/#/projects/${id}/export`);
    await expect(page.getByTestId("output-pending")).toBeVisible({ timeout: 20000 });
    await expect(page.getByTestId("output-confirm")).toHaveCount(0);

    const cuts = (await (await page.request.get(`${base}/cuts`)).json()).segments;
    cuts[1].locked = true;
    expect((await page.request.put(`${base}/cuts`, { data: { segments: cuts } })).ok()).toBeTruthy();

    await page.goto(`/#/projects/${id}/review`);
    await expect(page.getByTestId("review-clip-1")).toBeVisible({ timeout: 20000 });
    await page.getByTestId("review-render").click();
    const alert = page.locator(".re-message.error").filter({ hasText: "第 2 段" });
    await expect(alert).toBeVisible({ timeout: 20000 });
    await expect(page.getByTestId("review-clip-1")).toHaveClass(/failed/);
    await alert.getByRole("button", { name: /第 2 段/ }).click();
    await expect(page.getByTestId("review-cut-editor")).toContainText("第 2 段");
    await page.screenshot({ path: "test-results/draft-render-error.png", fullPage: true });

    // Unlock and render: the renderer should find suitable footage automatically.
    cuts[1].locked = false;
    expect((await page.request.put(`${base}/cuts`, { data: { segments: cuts } })).ok()).toBeTruthy();
    await page.reload();
    await expect(page.getByTestId("review-clip-1")).toBeVisible({ timeout: 20000 });
    await page.getByTestId("review-render").click();
    await expect
      .poll(async () => {
        const current = await (await page.request.get(base)).json();
        return { pending: current.render_pending, status: current.job?.status };
      }, { timeout: 120000 })
      .toEqual({ pending: false, status: "succeeded" });
    const rendered = await review();
    expect(rendered.clips[1].transition).toBe("dissolve");
    expect(rendered.clips[1].source_duration).toBeGreaterThan(1);

    await page.goto(`/#/projects/${id}/export`);
    await page.getByTestId("output-confirm").click({ timeout: 20000 });
    await expect(page.getByTestId("confirm-download")).toBeVisible({ timeout: 20000 });
  } finally {
    await page.goto("about:blank");
    await page.request.delete(base);
    await page.request.delete(`${base}/permanent`);
  }
});
