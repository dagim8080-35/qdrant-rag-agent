import type { NextConfig } from "next";

const apiBaseUrl = (process.env.RAG_API_URL || "http://127.0.0.1:8000").replace(
  /\/$/,
  ""
);
const isDev = process.env.NODE_ENV === "development";

const nextConfig: NextConfig = isDev
  ? {
      async rewrites() {
        return [
          {
            source: "/api/:path*",
            destination: `${apiBaseUrl}/api/:path*`,
          },
        ];
      },
    }
  : {
      output: "export",
      images: {
        unoptimized: true,
      },
    };

export default nextConfig;
