import express from "express";
import dotenv from "dotenv";
import path from "path";
import { fileURLToPath } from "url";
import { GoogleGenAI } from "@google/genai";
import multer from "multer";

dotenv.config();

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const app = express();
const upload = multer({
  storage: multer.memoryStorage(),
  limits: {
    fileSize: 5 * 1024 * 1024
  },
  fileFilter: (req, file, cb) => {
    if (["image/jpeg", "image/png", "image/webp"].includes(file.mimetype)) {
      cb(null, true);
    } else {
      cb(new Error("Only JPG, PNG and WebP images are allowed."));
    }
  }
});
const PORT = Number(process.env.PORT) || 3000;
const PRIMARY_MODEL = process.env.GEMINI_MODEL || "gemini-3.5-flash-lite";
const FALLBACK_MODELS = ["gemini-3.5-flash-lite", "gemini-4-neon"];

app.use(express.json({ limit: "1mb" }));
app.use(express.static(path.join(__dirname, "public")));

const LANGUAGE_MAP = {
  auto: "Auto-Detect",
  en: "English",
  hi: "Hindi (हिन्दी)",
  or: "Odia (ଓଡ଼ିଆ)",
  bn: "Bengali (বাংলা)",
  pa: "Punjabi (ਪੰਜਾਬੀ)",
  gu: "Gujarati (ગુજરાતી)",
  mr: "Marathi (मराठी)",
  ta: "Tamil (தமிழ்)",
  te: "Telugu (తెలుగు)",
  kn: "Kannada (ಕನ್ನಡ)",
  ml: "Malayalam (മലയാളം)",
  as: "Assamese (অসমীয়া)",
  ur: "Urdu (اردو)",
  sa: "Sanskrit (संस्कृतम्)",
  es: "Spanish (Español)",
  fr: "French (Français)",
  de: "German (Deutsch)",
  ja: "Japanese (日本語)",
  ko: "Korean (한국어)",
  zh: "Chinese (中文)",
  ar: "Arabic (العربية)",
  pt: "Portuguese (Português)",
  ru: "Russian (Русский)",
  it: "Italian (Italiano)",
  tr: "Turkish (Türkçe)",
  id: "Indonesian (Bahasa Indonesia)"
};

function isApiKeyConfigured() {
  const key = (process.env.GEMINI_API_KEY || "").trim();
  return Boolean(key && key !== "your_gemini_api_key_here");
}

// Health check endpoint (never exposes the API key)
app.get("/api/health", (req, res) => {
  res.json({
    ok: true,
    apiConfigured: isApiKeyConfigured(),
    model: PRIMARY_MODEL
  });
});

// Secure Gemini chat endpoint
app.post("/api/chat", async (req, res) => {
  try {
    if (!isApiKeyConfigured()) {
      return res.status(503).json({
        error:
          "Server is missing GEMINI_API_KEY. Copy .env.example to .env, add your Gemini API key, and restart the server.",
        code: "MISSING_API_KEY"
      });
    }

    const {
      message,
      history = [],
      language = "auto",
      detectedLanguage = "en"
    } = req.body || {};

    if (!message || typeof message !== "string" || !message.trim()) {
      return res.status(400).json({
        error: "Please type a message before sending.",
        code: "EMPTY_MESSAGE"
      });
    }

    const trimmedMessage = message.trim().slice(0, 12000);
    const selectedLabel = LANGUAGE_MAP[language] || language;
    const detectedLabel = LANGUAGE_MAP[detectedLanguage] || "English";

    const languageRule =
      language === "auto"
        ? `LANGUAGE RULE (STRICT):
1. Detect the exact language of the user's latest message automatically (supporting Hindi, Odia, Bengali, Punjabi, Gujarati, Marathi, Tamil, Telugu, Kannada, Malayalam, Assamese, Urdu, Sanskrit, English, and all international languages—including Indian or international languages written in Latin/Roman letters). Hint from client script detector: ${detectedLabel}.
2. Reply strictly and naturally in that SAME language and its native script (for example: Hindi in Devanagari, Odia in ଓଡ଼ିଆ, Bengali in বাংলা, Punjabi in ਗੁਰਮੁਖੀ, Gujarati in ગુજરાતી, Marathi in मराठी, Tamil in தமிழ், Telugu in తెలుగు, Kannada in ಕನ್ನಡ, Malayalam in മലയാളം, Assamese in অসমীয়া, Urdu in اردو, Sanskrit in संस्कृतम्).`
        : `LANGUAGE RULE (STRICT):
The user selected ${selectedLabel}. You MUST reply strictly and naturally in ${selectedLabel} using its native script, unless the user explicitly asks you to translate something into another language.`;

    const systemInstruction = `You are NEXT AI ("Your Personal Artificial Intelligence"), a warm, accurate, clear, and beginner-friendly AI assistant.
${languageRule}
Format answers cleanly using short paragraphs, bullet points, or code blocks when helpful.`;

    // Build clean alternating conversation history for Gemini
    const contents = [];
    if (Array.isArray(history)) {
      for (const item of history.slice(-16)) {
        if (!item || typeof item.content !== "string" || !item.content.trim()) {
          continue;
        }
        const role = item.role === "assistant" ? "model" : "user";
        const last = contents[contents.length - 1];
        if (last && last.role === role) {
          last.parts[0].text += `\n\n${item.content.trim()}`;
        } else {
          contents.push({
            role,
            parts: [{ text: item.content.trim() }]
          });
        }
      }
    }

    // Gemini requires conversations to start with a user turn
    while (contents.length > 0 && contents[0].role !== "user") {
      contents.shift();
    }

    // Ensure the latest user message is present at the end
    const lastTurn = contents[contents.length - 1];
    if (!lastTurn || lastTurn.role !== "user") {
      contents.push({
        role: "user",
        parts: [{ text: trimmedMessage }]
      });
    } else if (!lastTurn.parts[0].text.endsWith(trimmedMessage)) {
      lastTurn.parts[0].text = trimmedMessage;
    }

    const ai = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY.trim() });

    const modelsToTry = [
      PRIMARY_MODEL,
      ...FALLBACK_MODELS.filter((m) => m !== PRIMARY_MODEL)
    ];

    let response = null;
    let usedModel = PRIMARY_MODEL;
    let lastError = null;

    for (const modelName of modelsToTry) {
      try {
        usedModel = modelName;
        response = await ai.models.generateContent({
          model: modelName,
          contents,
          config: {
            systemInstruction,
            temperature: 0.7
          }
        });
        break;
      } catch (err) {
        lastError = err;
        const msg = String(err?.message || "");
        const isModelUnavailable =
          msg.includes("not found") ||
          msg.includes("404") ||
          msg.includes("not supported");
        if (!isModelUnavailable) {
          throw err;
        }
      }
    }

    if (!response) {
      throw lastError || new Error("No compatible Gemini model responded.");
    }

    const replyText = response?.text?.trim();
    if (!replyText) {
      return res.status(502).json({
        error:
          "Gemini returned an empty response (it may have been blocked by safety filters). Try rephrasing your question.",
        code: "EMPTY_AI_RESPONSE"
      });
    }

    res.json({
      reply: replyText,
      model: usedModel
    });
  } catch (err) {
    console.error("Gemini API Error:", err);

    const rawMsg = String(err?.message || "Unknown server error");
    const status = err?.status || err?.code;

    if (
      status === 401 ||
      status === 403 ||
      rawMsg.includes("API_KEY_INVALID") ||
      rawMsg.includes("API key not valid")
    ) {
      return res.status(401).json({
        error:
          "Your GEMINI_API_KEY is invalid or unauthorized. Please verify the key in your .env file and restart the server.",
        code: "INVALID_API_KEY"
      });
    }

    if (status === 429 || rawMsg.includes("429") || rawMsg.includes("quota")) {
      return res.status(429).json({
        error:
          "Gemini API rate limit or quota reached. Please wait a few seconds and try again.",
        code: "RATE_LIMIT"
      });
    }

    res.status(500).json({
      error: `AI request failed: ${rawMsg}`,
      code: "GEMINI_API_ERROR"
    });
  }
});

// NEXT AI - AI Photo Editor
app.post("/api/edit-image", upload.single("photo"), async (req, res) => {
  try {
    if (!isApiKeyConfigured()) {
      return res.status(503).json({
        error: "Gemini API key is not configured."
      });
    }

    if (!req.file) {
      return res.status(400).json({
        error: "Please upload a JPG, PNG or WebP photo."
      });
    }

    const prompt = String(req.body.prompt || "").trim();

    if (!prompt) {
      return res.status(400).json({
        error: "Please describe how you want to edit the photo."
      });
    }

    const ai = new GoogleGenAI({
      apiKey: process.env.GEMINI_API_KEY.trim()
    });

    const response = await ai.models.generateContent({
      model: "gemini-2.5-flash-image",
      contents: [
        {
          role: "user",
          parts: [
            {
              inlineData: {
                mimeType: req.file.mimetype,
                data: req.file.buffer.toString("base64")
              }
            },
            {
              text: `Edit the uploaded photo according to these instructions: ${prompt}. Preserve the person's identity and facial features as much as possible.`
            }
          ]
        }
      ],
      config: {
        responseModalities: ["TEXT", "IMAGE"]
      }
    });

    const parts = response.candidates?.[0]?.content?.parts || [];

    const imagePart = parts.find(part => part.inlineData?.data);

    if (!imagePart) {
      return res.status(502).json({
        error: "The AI did not return an edited image. Please try again."
      });
    }

    res.json({
      success: true,
      image: `data:${imagePart.inlineData.mimeType};base64,${imagePart.inlineData.data}`
    });

  } catch (error) {
    console.error("Photo Editing Error:", error.message);

    res.status(500).json({
      error: "Photo editing failed. Please try again later."
    });
  }
});
// Serve index.html for any other route
app.get("*", (req, res) => {
  res.sendFile(path.join(__dirname, "public", "index.html"));
});

app.listen(PORT, "0.0.0.0", () => {
  console.log(`NEXT AI running at http://localhost:${PORT}`);
});
