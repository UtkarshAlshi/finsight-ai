import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  // Self-contained server bundle for the Docker image (deploy/docker/web.Dockerfile).
  output: "standalone",
  // Compression buffers responses, which would hold back the SSE answer stream.
  compress: false,
  async rewrites() {
    // /api/v1/query on the web origin → ${BACKEND_URL}/api/v1/query.
    // (The previous rule stripped the /api prefix, so /api/v1/query reached
    // the backend as /v1/query and 404'd.)
    return [
      {
        source: "/api/:path*",
        destination: `${process.env.BACKEND_URL ?? "http://localhost:8000"}/api/:path*`,
      },
    ];
  },
};

export default nextConfig;
