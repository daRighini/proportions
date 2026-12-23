// Decode an image file to pixels, the way the Python side does: EXIF
// orientation applied, transparency over white, at most `maxSide` pixels long.

export class ImageError extends Error {}

export async function decodeImage(blob, maxSide) {
  let bitmap;
  try {
    // Embedded colour profiles are ignored, as they were when the models were
    // trained and when the reference ranges were calibrated.
    bitmap = await createImageBitmap(blob, { imageOrientation: "from-image", colorSpaceConversion: "none" });
  } catch {
    throw new ImageError("The file could not be read as an image.");
  }
  const scale = Math.min(1, maxSide / Math.max(bitmap.width, bitmap.height));
  const width = scale < 1 ? Math.round(bitmap.width * scale) : bitmap.width;
  const height = scale < 1 ? Math.round(bitmap.height * scale) : bitmap.height;
  const canvas = new OffscreenCanvas(width, height);
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.fillStyle = "#fff";
  ctx.fillRect(0, 0, width, height);
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(bitmap, 0, 0, width, height);
  bitmap.close();
  return { data: ctx.getImageData(0, 0, width, height).data, width, height, scale };
}
