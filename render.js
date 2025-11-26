import puppeteer from "puppeteer";
import fs from "fs";
import ffmpeg from "fluent-ffmpeg";
import ffmpegPath from "ffmpeg-static";

const FRAMES = 600;       // 10 seconds @ 60fps
const WIDTH = 1920;
const HEIGHT = 1080;
const OUT = "./frames";

async function main() {
    if (!fs.existsSync(OUT)) fs.mkdirSync(OUT);

    const browser = await puppeteer.launch({
        headless: "new",
        defaultViewport: { width: WIDTH, height: HEIGHT }
    });

    const page = await browser.newPage();

    await page.goto("file://" + process.cwd() + "/v1.html");

    // start everything inside the page
    await page.evaluate(() => {
        window.isRendering = true;
        init();
        setupAudio();
    });

    console.log("Rendering frames...");
    for (let i = 0; i < FRAMES; i++) {
        await page.evaluate(() => animate());
        const file = `${OUT}/frame-${String(i).padStart(5, "0")}.png`;
        const png = await page.screenshot({ omitBackground: false });
        fs.writeFileSync(file, png);
    }

    await browser.close();
    console.log("Frames complete. Combining video...");

    ffmpeg()
        .setFfmpegPath(ffmpegPath)
        .input(`${OUT}/frame-%05d.png`)
        .input("1.wav")
        .outputOptions([
            "-c:v qtrle",
            "-pix_fmt argb",
            "-r 60"
        ])
        .save("visualizer.mov")
        .on("end", () => console.log("DONE → visualizer.mov"));
}

main();
