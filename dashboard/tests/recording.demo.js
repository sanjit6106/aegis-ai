import { test, expect } from "@playwright/test";

test("capture the isolated portfolio walkthrough", async ({ page }) => {
  await page.goto("/dashboard/");
  await expect(page.getByText("Recorded demo")).toBeVisible();
  await expect(page.getByRole("img")).toHaveAttribute("aria-label", /to 2252/);
  await expect(page.getByText("AEGIS-05965DAE")).toBeVisible();
  await page.evaluate(() => document.fonts.ready);
  await page.screenshot({ path: "../docs/overview.png", fullPage: true });
  await page.getByRole("button", { name: "Investigations" }).click();
  await page.getByText("AEGIS-05965DAE").click();
  await expect(page.getByText(/metric_12/)).toBeVisible();
  await page.screenshot({ path: "../docs/investigation.png" });
  await page.keyboard.press("Escape");
  await page.getByRole("button", { name: "Model health" }).click();
  await expect(page.getByText("1 of 10 passed")).toBeVisible();
});
