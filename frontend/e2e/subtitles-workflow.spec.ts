import { expect, test } from "@playwright/test";

test.use({ browserName: "firefox", actionTimeout: 10000, screenshot: "only-on-failure" });

function shortenWav(input: Buffer, seconds: number): Buffer {
  expect(input.toString("ascii", 0, 4)).toBe("RIFF");
  let offset = 12;
  let format: Buffer | null = null;
  let byteRate = 0;
  let align = 1;
  while (offset + 8 <= input.length) {
    const kind = input.toString("ascii", offset, offset + 4);
    const size = input.readUInt32LE(offset + 4);
    const body = input.subarray(offset + 8, Math.min(input.length, offset + 8 + size));
    if (kind === "fmt ") {
      format = Buffer.from(input.subarray(offset, offset + 8 + size + (size % 2)));
      byteRate = body.readUInt32LE(8);
      align = body.readUInt16LE(12) || 1;
    } else if (kind === "data" && format) {
      const length = Math.min(body.length, Math.floor((byteRate * seconds) / align) * align);
      const header = Buffer.alloc(12);
      header.write("RIFF", 0, "ascii");
      header.writeUInt32LE(4 + format.length + 8 + length, 4);
      header.write("WAVE", 8, "ascii");
      const data = Buffer.alloc(8);
      data.write("data", 0, "ascii");
      data.writeUInt32LE(length, 4);
      return Buffer.concat([header, format, data, body.subarray(0, length)]);
    }
    offset += 8 + size + (size % 2);
  }
  throw new Error("測試音訊不是可讀取的 WAV");
}

test("subtitles persist through editing, MKV rendering, and output confirmation", async ({ page }) => {
  test.setTimeout(420000);
  await page.setViewportSize({ width: 1600, height: 1000 });
  page.on("dialog", (dialog) => dialog.accept());
  const existing = process.env.E2E_SUBTITLE_PROJECT;
  const source = existing || "7c5825e0131149b39354e8133ff2797d";
  const duplicate = existing
    ? await page.request.post(`/api/projects/${source}/duplicate`)
    : await page.request.post("/api/projects", {
        data: {
          name: "E2E 字幕流程",
          settings: { use_character: false, params: { render: { width: 1280, height: 720, preset: "ultrafast" } } },
        },
      });
  expect(duplicate.ok(), await duplicate.text()).toBeTruthy();
  const project = await duplicate.json();
  const id: string = project.id;
  const base = `/api/projects/${id}`;
  const get = async (suffix = "") => {
    const response = await page.request.get(`${base}${suffix}`);
    expect(response.ok(), `${suffix}: ${await response.text()}`).toBeTruthy();
    return response.json();
  };

  try {
    if (!existing) {
      const videoResponse = await page.request.get(`/api/projects/${source}/media/video_00`);
      const audioResponse = await page.request.get(`/api/projects/${source}/media/audio`);
      expect(videoResponse.ok()).toBeTruthy();
      expect(audioResponse.ok()).toBeTruthy();
      const uploaded = await page.request.post(`${base}/inputs`, {
        multipart: {
          videos: { name: "video.mp4", mimeType: "video/mp4", buffer: await videoResponse.body() },
          audio: { name: "audio.wav", mimeType: "audio/wav", buffer: shortenWav(await audioResponse.body(), 7) },
          lyrics: { name: "lyrics.lrc", mimeType: "text/plain", buffer: Buffer.from("[00:01.00]第一句\n[00:04.00]第二句\n") },
        },
      });
      expect(uploaded.ok(), await uploaded.text()).toBeTruthy();
      const started = await page.request.post(`${base}/start`, { data: { mode: "direct" } });
      expect(started.ok(), await started.text()).toBeTruthy();
      await expect.poll(async () => {
        const response = await page.request.get(base);
        if (response.status() === 429) return false;
        expect(response.ok(), await response.text()).toBeTruthy();
        const current = await response.json();
        if (current.job?.status === "failed") throw new Error(current.job.error || current.job.message);
        return current.job?.status === "succeeded" && current.has_film;
      }, { timeout: 240000, intervals: [5000] }).toBeTruthy();
    }
    await page.goto(`/#/projects/${id}/review`);
    await expect(page.getByTestId("review-page")).toBeVisible({ timeout: 20000 });
    await page.getByTestId("review-next-subtitles").click();
    await expect(page.getByTestId("subtitle-page")).toBeVisible();

    await page.getByTestId("subtitle-import-open").click();
    await page.getByTestId("subtitle-import-text").fill(
      "1\n00:00:01,000 --> 00:00:03,500\n白い世界\n\n2\n00:00:04,000 --> 00:00:06,000\n第二句歌詞\n",
    );
    await page.getByTestId("subtitle-import-apply").click();
    // The project already has two lines, so wait for the import panel to close.
    await expect(page.getByTestId("subtitle-import-text")).toHaveCount(0);
    await expect(page.getByTestId("subtitle-line")).toHaveCount(2);

    await page.getByTestId("subtitle-layout").selectOption("double");
    await page.getByTestId("subtitle-early").check();
    await page.getByTestId("subtitle-size").fill("128");
    await page.getByTestId("subtitle-margin").fill("100");
    await expect.poll(async () => {
      const data = await get("/subtitles");
      return [data.settings.size, data.settings.margin, data.settings.layout, data.settings.early, data.lyrics.length];
    }).toEqual([128, 100, "double", true, 2]);

    const video = page.getByTestId("subtitle-video");
    await expect.poll(() => video.evaluate((element: HTMLVideoElement) => element.readyState), { timeout: 60000 }).toBeGreaterThanOrEqual(1);
    await video.evaluate((element: HTMLVideoElement) => {
      element.pause();
      element.currentTime = 2;
    });
    await expect(page.getByTestId("subtitle-preview-line")).toHaveCount(2);
    await page.screenshot({ path: "test-results/subtitles-desktop.png", fullPage: true });

    // A short press selects the subtitle without moving it.
    const line = page.getByTestId("subtitle-preview-line").first();
    const box = await line.boundingBox();
    expect(box).not.toBeNull();
    await page.mouse.move(box!.x + box!.width / 2, box!.y + box!.height / 2);
    await page.mouse.down();
    await page.mouse.up();
    expect((await get("/subtitles")).settings.x).toBeNull();

    await page.mouse.move(box!.x + box!.width / 2, box!.y + box!.height / 2);
    await page.mouse.down();
    await page.waitForTimeout(500);
    await page.mouse.move(box!.x + box!.width / 2, box!.y + box!.height / 2 - 80, { steps: 5 });
    await page.mouse.up();
    await expect.poll(async () => (await get("/subtitles")).settings.rows?.[0]?.y ?? null).not.toBeNull();
    expect((await get("/subtitles")).settings.rows[1].y).toBeNull();

    await page.getByTestId("subtitle-layout").selectOption("single");
    await expect.poll(async () => (await get("/subtitles")).settings.layout).toBe("single");
    const single = await get("/subtitles");
    expect(single.events[0].end).toBeLessThanOrEqual(single.events[1].start);

    await page.getByTestId("subtitle-annotation").selectOption("hiragana");
    await expect.poll(async () => {
      const data = await get("/subtitles");
      return (data.lyrics[0].words || []).map((word: any) => word.reading || "").join("");
    }, { timeout: 30000, intervals: [1000, 2000] }).not.toBe("");

    await page.getByTestId("subtitle-next").click();
    await expect(page.getByTestId("export-page")).toBeVisible();
    await page.getByTestId("output-container").selectOption("mkv");
    await page.getByTestId("subtitle-output-embed").check();
    await expect.poll(async () => {
      const output = (await get("/output-settings")).render;
      return [output.container, output.subtitle_output];
    }).toEqual(["mkv", "embed"]);

    await page.reload();
    await expect(page.getByTestId("output-container")).toHaveValue("mkv");
    await expect(page.getByTestId("subtitle-output-embed")).toBeChecked();
    await page.getByTestId("nav-subtitles").click();
    await expect(page.getByTestId("subtitle-size")).toHaveValue("128");
    await expect(page.getByTestId("subtitle-early")).toBeChecked();

    await page.setViewportSize({ width: 390, height: 844 });
    await page.screenshot({ path: "test-results/subtitles-mobile.png", fullPage: true });
    const overflow = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
    expect(overflow).toBeLessThanOrEqual(2);
    await page.setViewportSize({ width: 1600, height: 1000 });

    await page.getByTestId("nav-export").click();
    const renderResponse = page.waitForResponse(
      (response) => response.url().endsWith(`${base}/render`) && response.request().method() === "POST",
    );
    await page.getByTestId("output-render").click();
    const started = await renderResponse;
    expect(started.ok(), await started.text()).toBeTruthy();
    await expect.poll(async () => {
      const response = await page.request.get(base);
      if (response.status() === 429) return false;
      expect(response.ok(), await response.text()).toBeTruthy();
      const current = await response.json();
      if (current.job?.error || current.job?.status === "failed") throw new Error(current.job.error || current.job.message);
      return current.job?.status === "succeeded" && !current.render_pending;
    }, { timeout: 180000, intervals: [3000, 5000] }).toBeTruthy();

    await expect(page.getByTestId("export-page")).toBeVisible({ timeout: 20000 });
    await page.getByTestId("nav-review").click();
    await expect(page.getByTestId("review-page")).toBeVisible({ timeout: 20000 });
    const reviewVideo = page.locator(".re-preview > video");
    await expect.poll(() => reviewVideo.evaluate((element: HTMLVideoElement) => element.readyState), { timeout: 60000 }).toBeGreaterThanOrEqual(1);
    await reviewVideo.evaluate((element: HTMLVideoElement) => {
      element.pause();
      element.currentTime = 2;
    });
    // Readings may sit between the characters.
    await expect(page.getByTestId("review-lyric-preview")).toContainText(/第.*二.*句.*歌.*詞/);
    await expect(page.locator(".re-preview-frame .sub-ruby").first()).toBeVisible();
    await page.getByTestId("nav-export").click();
    await expect(page.getByTestId("export-page")).toBeVisible();
    await page.getByTestId("output-confirm").click();
    await expect(page.getByTestId("confirm-page")).toBeVisible();
    await expect(page.getByTestId("confirm-meta")).toContainText("MKV");
    await expect(page.getByTestId("confirm-meta")).toContainText("封裝為字幕軌");
    await expect.poll(
      () => page.getByTestId("film-preview").evaluate((element: HTMLVideoElement) => element.readyState),
      { timeout: 60000 },
    ).toBeGreaterThanOrEqual(1);
    await page.screenshot({ path: "test-results/confirm-desktop.png", fullPage: true });

    const downloadUrl = await page.getByTestId("confirm-download").getAttribute("href");
    expect(downloadUrl).toBeTruthy();
    const downloaded = await page.request.get(downloadUrl!);
    expect(downloaded.ok()).toBeTruthy();
    const bytes = await downloaded.body();
    expect(bytes.subarray(0, 4).toString("hex")).toBe("1a45dfa3");
    expect(bytes.includes(Buffer.from("S_TEXT/ASS"))).toBeTruthy();

    await page.getByTestId("confirm-complete").click();
    await expect.poll(async () => (await get()).status).toBe("completed");
  } catch (error) {
    console.log("Subtitle test page:", page.url(), (await page.locator("body").innerText().catch(() => "")).slice(0, 2000));
    throw error;
  } finally {
    await page.goto("about:blank");
    const current = await page.request.get(base);
    if (current.ok()) {
      const data = await current.json();
      if (data.job && ["queued", "running", "uploading"].includes(data.job.status)) {
        await page.request.post(`${base}/cancel`);
        await page.waitForTimeout(2000);
      }
      await page.request.delete(base);
      await page.request.delete(`${base}/permanent`);
    }
  }
});
