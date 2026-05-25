import Fastify from "fastify";
import fetch from "node-fetch";

const fastify = Fastify({ logger: true });

// Configuration
// Thanks to LM Link, both models are available at the same local address!
const API_URL      = "http://127.0.0.1:1234"; 
const CHAT_COMPLETIONS_ENDPOINT = `${API_URL}/v1/chat/completions`;
const VISION_MODEL = "google/gemma-4-e4b";
const TEXT_MODEL   = "openai/gpt-oss-20b";

// Image cache (Map) – 1 day TTL
const imageCache = new Map(); // key=imageUrl → {desc:string, ts:number, size:number}
let currentCacheSizeBytes = 0;
// Map to track inflight requests for deduplication
const inflightRequests = new Map();
const CACHE_TTL_MS = 24 * 60 * 60 * 1000;
// Maximum cache size in megabytes
const CACHE_MAX_SIZE_MB = 50;

// Periodic background cleanup of old entries
setInterval(() => {
  const now = Date.now();
  for (const [url, entry] of imageCache.entries()) {
    if (now - entry.ts >= CACHE_TTL_MS) {
      currentCacheSizeBytes -= entry.size;
      imageCache.delete(url);
    }
  }
}, 15 * 60 * 1000).unref(); // Every 15 minutes, unref() to avoid blocking the event loop

function purgeExpired() {
  const now = Date.now();
  for (const [url, entry] of imageCache.entries()) {
    if (now - entry.ts >= CACHE_TTL_MS) {
      currentCacheSizeBytes -= entry.size;
      imageCache.delete(url);
    }
  }

  // Size‑based eviction: remove oldest entries until within quota
  const maxBytes = CACHE_MAX_SIZE_MB * 1024 * 1024;
  while (currentCacheSizeBytes > maxBytes && imageCache.size > 0) {
    const oldestKey = imageCache.keys().next().value;
    const entry = imageCache.get(oldestKey);
    if (entry) currentCacheSizeBytes -= entry.size;
    imageCache.delete(oldestKey);
  }
}

/**
 * Get image description.
 * @param {string} imageUrl Image URL
 * @returns {Promise<string>} Description or error message
 */
async function tryImageDescription(imageUrl) {
  // Check cache first
  const cacheEntry = imageCache.get(imageUrl);
  if (cacheEntry && Date.now() - cacheEntry.ts < CACHE_TTL_MS) {
    fastify.log.info(`Cache hit: returning previously generated description for ${imageUrl}`);
    return cacheEntry.desc;
  }

  // Deduplication: wait for an in-flight request if one exists
  if (inflightRequests.has(imageUrl)) {
    fastify.log.info(`Waiting for an already pending description request for ${imageUrl}`);
    return inflightRequests.get(imageUrl);
  }

  const fetchPromise = (async () => {
    try {
      const payload = {
        model: VISION_MODEL,
        messages: [
          {
            role: "user",
            content: [
              { type: "text", text: "Describe the main subject(s) in the image, including key objects and setting." },
              { type: "image_url", image_url: { url: imageUrl } }
            ]
          }
        ],
        stream: false
      };

      const res = await fetch(CHAT_COMPLETIONS_ENDPOINT, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload)
      });

      if (!res.ok) throw new Error(`Vision offline (${res.status})`);
      const data = await res.json();
      const desc = data?.choices?.[0]?.message?.content || "(no description)";

      // Update cache with size accounting
      const oldEntry = imageCache.get(imageUrl);
      if (oldEntry) {
        currentCacheSizeBytes -= oldEntry.size;
      }
      const sizeDelta = Buffer.byteLength(imageUrl, 'utf8') + Buffer.byteLength(desc, 'utf8');
      imageCache.set(imageUrl, { desc, ts: Date.now(), size: sizeDelta });
      currentCacheSizeBytes += sizeDelta;

      purgeExpired();
      return desc;
    } finally {
      inflightRequests.delete(imageUrl);
    }
  })();

  inflightRequests.set(imageUrl, fetchPromise);
  return fetchPromise;
}

// Main chat route
fastify.post("/v1/chat/completions", async (req, reply) => {
  const body = req.body;
  const messages = body.messages || [];

  for (const msg of messages) {
    if (Array.isArray(msg.content)) {
      let textParts = [];
      const imageUrls = [];

      for (const item of msg.content) {
        if (item.type === "image_url") imageUrls.push(item.image_url.url);
        if (item.type === "text") textParts.push(item.text);
      }

      if (imageUrls.length > 0) {
        fastify.log.info("Image(s) found, attempting to describe...");
        const descriptions = await Promise.all(imageUrls.map(url => tryImageDescription(url)));
        for (const desc of descriptions) {
          textParts.push(`\n[System notification: an image is attached. Vision description: ${desc}]`);
        }
        msg.content = textParts.join(" ");
      }
    }
  }

  body.model = TEXT_MODEL;

  const res = await fetch(CHAT_COMPLETIONS_ENDPOINT, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body)
  });

  const data = await res.json();
  reply.send(data);
});

// Catch‑all proxy for all other /v1/* endpoints
fastify.all("/v1/*", async (req, reply) => {
  const upstreamUrl = `${API_URL}${req.raw.url}`;
  // Forward headers, overriding host to match upstream
  const forwardedHeaders = { ...req.headers, host: new URL(API_URL).host };
  const bodyToSend = ["GET", "HEAD"].includes(req.method) ? undefined : JSON.stringify(req.body);

  try {
    const upstreamRes = await fetch(upstreamUrl, {
      method: req.method,
      headers: forwardedHeaders,
      body: bodyToSend,
    });

    reply.code(upstreamRes.status);
    // Copy all headers except transfer‑encoding (handled by Fastify)
    upstreamRes.headers.forEach((value, key) => {
      if (key.toLowerCase() !== "transfer-encoding") {
        reply.header(key, value);
      }
    });

    const contentType = upstreamRes.headers.get("content-type");
    if (contentType && contentType.includes("application/json")) {
      const data = await upstreamRes.json();
      reply.send(data);
    } else {
      const buffer = await upstreamRes.arrayBuffer();
      reply.send(Buffer.from(buffer));
    }
  } catch (err) {
    fastify.log.error(`Proxy error forwarding ${req.method} ${upstreamUrl}: ${err.message}`);
    reply.code(502).send({ error: "Bad Gateway" });
  }
});

// Start server
fastify.listen({ port: 8080, host: "127.0.0.1" }, (err, address) => {
  if (err) {
    fastify.log.error(err);
    process.exit(1);
  }
  fastify.log.info(`Proxy started on ${address}`);
});