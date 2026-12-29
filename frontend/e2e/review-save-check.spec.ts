import { expect, test } from "@playwright/test";

test.use({ browserName: "firefox", actionTimeout: 10000, screenshot: "only-on-failure" });

test("save review edits and preview current materials", async ({ page }) => {
  test.setTimeout(120000);
  await page.setViewportSize({ width: 1920, height: 1080 });
  const duplicate = await page.request.post("/api/projects/7c5825e0131149b39354e8133ff2797d/duplicate");
  expect(duplicate.ok(), await duplicate.text()).toBeTruthy();
  const project = await duplicate.json();
  const id = project.id;
  const job = project.active_job_id;
  const get = async (path: string) => (await page.request.get(`/api/projects/${id}${path}`)).json();
  const review = async () => (await page.request.get(`/api/jobs/${job}/review`)).json();
  const dialogs: string[] = [];
  page.on("dialog", async (dialog) => {
    dialogs.push(dialog.message());
    await dialog.dismiss();
  });

  try {
    const initial = await get("/cuts");
    const segments = Array.from({ length: 6 }, (_, index) => ({
      ...initial.segments[0],
      id: `seg_${String(index + 1).padStart(3, "0")}`,
      start: index * 2,
      end: (index + 1) * 2,
      origin: "manual",
      locked: false,
      preferred_video_id: null,
      preferred_scene_id: null,
    }));
    expect((await page.request.put(`/api/projects/${id}/cuts`, { data: { segments } })).ok()).toBeTruthy();
    const replanned = await page.request.post(`/api/projects/${id}/replan`, { data: { mode: "cuts", render: false } });
    expect(replanned.ok(), await replanned.text()).toBeTruthy();

    await page.goto(`/#/projects/${id}/review`);
    await expect(page.getByTestId("review-clip-1")).toBeVisible({ timeout: 20000 });
    const before = await review();
    await page.getByTestId("review-clip-1").click();
    const candidates = page.locator(".re-candidate");
    await expect(candidates.first()).toBeVisible();
    await candidates.first().click();
    await expect(page.getByTestId("review-page")).toHaveAttribute("data-review-dirty", "1");

    const inspector = page.getByTestId("review-inspector");
    await inspector.locator("select").last().selectOption("dissolve");
    await page.getByTestId("review-save").click();
    await expect(page.getByTestId("review-page")).toHaveAttribute("data-review-dirty", "0", { timeout: 10000 });

    const saved = await review();
    expect(saved.clips[1].scene_id).not.toBe(before.clips[1].scene_id);
    expect(saved.clips[1].transition).toBe("dissolve");
    for (const index of [0, 2, 3, 4, 5]) {
      expect(saved.clips[index].scene_id).toBe(before.clips[index].scene_id);
      expect(saved.clips[index].source_start).toBe(before.clips[index].source_start);
    }

    await page.getByTestId("nav-materials").click();
    await expect(page.getByTestId("materials-page")).toBeVisible();
    expect(dialogs).toEqual([]);
    await page.getByTestId("nav-review").click();
    await expect(page.getByTestId("review-clip-1")).toBeVisible({ timeout: 20000 });

    const thumb = page.getByTestId("review-clip-1").locator("img").first();
    await expect(thumb).toHaveAttribute("src", new RegExp(`/${saved.clips[1].video_id}/${saved.clips[1].scene_id}/thumbnail`));

    await page.getByTestId("review-clip-1").click();
    // A rendered film remains visible after edits. Simulate a project without a
    // film to verify that source-segment preview is still available in that case.
    await expect(page.getByTestId("review-edit-preview")).toHaveCount(0);
    await expect(page.getByTestId("review-render-pending")).toBeVisible();
    const projectRoute = new RegExp(`/api/projects/${id}(?:\\?.*)?$`);
    await page.route(projectRoute, async (route) => {
      if (route.request().method() !== "GET") {
        await route.continue();
        return;
      }
      const response = await route.fetch();
      const data = await response.json();
      data.has_film = false;
      data.film_job_id = null;
      await route.fulfill({ response, json: data });
    });
    await page.reload();
    await expect(page.getByTestId("review-clip-1")).toBeVisible({ timeout: 20000 });
    await page.getByTestId("review-clip-1").click();
    const preview = page.getByTestId("review-edit-preview").locator("video");
    await expect(preview).toBeVisible();
    await expect(page.getByTestId("review-edit-preview")).toContainText("素材預覽");
    await expect
      .poll(async () =>
        preview.evaluate((v: HTMLVideoElement) => ({
          src: v.getAttribute("src")?.split("?")[0],
          time: Number(v.currentTime.toFixed(2)),
        })),
      )
      .toEqual({
        src: `/api/projects/${id}/media/${saved.clips[1].video_id}`,
        time: Number(saved.clips[1].source_start.toFixed(2)),
      });

    // Undo a transition change after saving it.
    await inspector.locator("select").last().selectOption("flash");
    await page.getByTestId("review-save").click();
    await expect(page.getByTestId("review-page")).toHaveAttribute("data-review-dirty", "0");
    expect((await review()).clips[1].transition).toBe("flash");
    await page.getByTestId("review-undo").click();
    await expect(page.getByTestId("review-page")).toHaveAttribute("data-review-dirty", "1");
    await page.getByTestId("review-save").click();
    await expect(page.getByTestId("review-page")).toHaveAttribute("data-review-dirty", "0");
    expect((await review()).clips[1].transition).toBe("dissolve");

    // Assign another material to a cut: timeline and preview update immediately.
    const current = await review();
    const materials = (await get("/materials")).materials;
    const used = new Set(current.clips.map((c: any) => `${c.video_id}:${c.scene_id}`));
    const unused = materials.find(
      (m: any) => !used.has(`${m.video_id}:${m.scene_id}`) && !m.auto_excluded && m.status !== "excluded",
    );
    expect(unused).toBeTruthy();
    await page.getByTestId("review-cut-2").click();
    await page.getByTestId("review-cut-material").selectOption(JSON.stringify([unused.video_id, unused.scene_id]));
    await expect(page.getByTestId("review-clip-2").locator("img").first()).toHaveAttribute(
      "src",
      new RegExp(`/${unused.video_id}/${unused.scene_id}/thumbnail`),
    );
    await page.getByTestId("review-clip-2").click();
    await expect
      .poll(async () => {
        const t = await preview.evaluate((v: HTMLVideoElement) => v.currentTime);
        return t >= unused.start_time - 0.05 && t < unused.end_time;
      })
      .toBeTruthy();
    await page.getByTestId("review-save").click();
    await expect(page.getByTestId("review-page")).toHaveAttribute("data-review-dirty", "0");
    await page.screenshot({ path: "test-results/review-edit-preview.png", fullPage: true });

    // Trim a material without replanning and verify the timeline follows the new range.
    const clip = current.clips[3];
    const material = materials.find((m: any) => m.video_id === clip.video_id && m.scene_id === clip.scene_id);
    const newStart = Number((clip.source_start + 0.5).toFixed(3));
    const put = await page.request.put(`/api/projects/${id}/materials`, {
      data: {
        materials: [
          {
            video_id: material.video_id,
            scene_id: material.scene_id,
            start_time: newStart,
            end_time: material.end_time,
            status: material.status,
            parts: [],
            note: "",
          },
        ],
      },
    });
    expect(put.ok(), await put.text()).toBeTruthy();
    await page.reload();
    await expect(page.getByTestId("review-clip-3")).toBeVisible({ timeout: 20000 });
    const src = await page.getByTestId("review-clip-3").locator("img").first().getAttribute("src");
    const stamp = Number(new URL(src!, "http://localhost").searchParams.get("time"));
    expect(stamp).toBeGreaterThanOrEqual(newStart);
    await page.getByTestId("review-clip-3").click();
    await expect.poll(async () => preview.evaluate((v: HTMLVideoElement) => v.currentTime)).toBeCloseTo(newStart, 1);

    // Playback follows the current edit across clips.
    await page.getByTestId("review-play").click();
    await expect
      .poll(async () => {
        const r = await review();
        const t = await preview.evaluate((v: HTMLVideoElement) => v.currentTime);
        return Math.abs(t - r.clips[4].source_start) < 1.2;
      }, { timeout: 10000 })
      .toBeTruthy();
    await page.getByTestId("review-play").click();

    await page.unroute(projectRoute);
    await page.reload();
    await expect(page.getByTestId("review-clip-1")).toBeVisible({ timeout: 20000 });
    await expect(page.getByTestId("review-edit-preview")).toHaveCount(0);
    await expect(page.locator(".re-preview > video")).toBeVisible();
  } finally {
    await page.goto("about:blank");
    await page.request.delete(`/api/projects/${id}`);
    await page.request.delete(`/api/projects/${id}/permanent`);
  }
});
