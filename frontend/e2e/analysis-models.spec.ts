import { expect, test } from "@playwright/test";

const NAMES = ["text_detect", "beat_this", "transnet", "semantic"];

test("analysis model switches are saved and survive a reload", async ({ page }) => {
  const before = await (await page.request.get("/api/settings")).json();
  test.skip(!before.features, "後端沒有提供分析模型設定");
  const open = async () => {
    await page.goto("/#/settings");
    await page.getByTestId("settings-tab-analysis").click();
    await expect(page.getByTestId("settings-features")).toBeVisible();
  };
  try {
    await open();
    for (const name of NAMES) {
      await expect(page.getByTestId(`settings-feature-${name}`)).toHaveValue(before.features[name]);
      await expect(page.getByTestId(`settings-feature-${name}-hint`)).toContainText(
        before.features_auto[name] ? "開啟" : "關閉",
      );
    }
    const next = before.features.transnet === "off" ? "on" : "off";
    await page.getByTestId("settings-feature-transnet").selectOption(next);
    await page.getByTestId("settings-save").click();
    await expect(page.getByTestId("settings-status")).toContainText("設定已儲存");
    const saved = await (await page.request.get("/api/settings")).json();
    expect(saved.features).toEqual({ ...before.features, transnet: next });
    const health = await (await page.request.get("/api/health")).json();
    if (next === "off") expect(health.capabilities.transnet).toBe(false);
    await page.getByTestId("status-summary").click();
    await expect(page.getByTestId("status-list")).toContainText(
      health.capabilities.transnet ? "使用 TransNetV2" : "直方圖加幀差",
    );
    await page.getByTestId("status-summary").click();
    await page.reload();
    await page.getByTestId("settings-tab-analysis").click();
    await expect(page.getByTestId("settings-feature-transnet")).toHaveValue(next);
  } finally {
    const restored = await page.request.post("/api/settings", { data: { features: before.features } });
    expect(restored.ok()).toBeTruthy();
  }
});

test("analysis model tab is hidden for an older backend", async ({ page }) => {
  await page.route("**/api/settings", async (route) => {
    const response = await route.fetch();
    const { features, features_auto, ...rest } = await response.json();
    await route.fulfill({ response, json: rest });
  });
  await page.goto("/#/settings");
  await expect(page.getByTestId("settings-save")).toBeVisible();
  await expect(page.getByTestId("settings-tab-analysis")).toHaveCount(0);
});
