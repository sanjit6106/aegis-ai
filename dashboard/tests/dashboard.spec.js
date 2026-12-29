import { test, expect } from "@playwright/test";
test("telemetry, incident receipt, investigation and mobile navigation", async ({
  page,
}) => {
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  await page.goto("/dashboard/");
  await expect(page.getByRole("img")).toHaveAttribute("aria-label", /to 99/);
  expect(
    await page
      .locator(".stats .stat")
      .evaluateAll((cards) => new Set(cards.map((c) => c.offsetTop)).size),
  ).toBe(1);
  await page.screenshot({ path: "test-results/desktop.png" });
  await page.getByText("AEGIS-TEST").click();
  await page.getByLabel("Operator name").fill("Local tester");
  await page.getByText("Acknowledge incident").click();
  await expect(page.getByText("Local tester")).toBeVisible();
  await page.getByRole("button", { name: "Investigations" }).click();
  await page.getByText("AEGIS-TEST").click();
  await expect(page.getByText("Review this incident")).toBeVisible();
  await page.keyboard.press("Escape");
  await page.getByText("New replay").click();
  await expect(page.getByLabel("Max investigations")).toHaveValue("0");
  await page.keyboard.press("Escape");
  await page.setViewportSize({ width: 390, height: 844 });
  await page.getByRole("button", { name: "Overview" }).click();
  await page.screenshot({ path: "test-results/mobile.png", fullPage: true });
  expect(
    await page.locator("nav").evaluate((n) => n.scrollWidth <= n.clientWidth),
  ).toBeTruthy();
  expect(
    await page.evaluate(() => document.body.scrollWidth),
  ).toBeLessThanOrEqual(390);
  expect(errors).toEqual([]);
});
test("registry and deployment gate", async ({ page }) => {
  await page.goto("/dashboard/");
  await page.getByRole("button", { name: "Model health" }).click();
  await expect(page.getByText("1 of 10 passed")).toBeVisible();
  await expect(page.getByText("Verified", { exact: true })).toHaveCount(5);
  await expect(page.getByText(/100 valid samples/)).toBeVisible();
});
test("launch and stop a replay with an isolated process double", async ({
  page,
}) => {
  await page.goto("/dashboard/");
  await page.getByRole("button", { name: "New replay" }).click();
  await page.getByRole("button", { name: "Start replay" }).click();
  const stop = page.getByRole("button", { name: /Stop / });
  await expect(stop).toBeVisible();
  await stop.click();
  await expect(page.locator(".context")).toContainText("interrupted");
  await expect(page.getByRole("button", { name: "New replay" })).toBeEnabled();
});
