import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Qdrant Cloud RAG Agent · Next.js",
  description: "LlamaIndex integrating RAG agent backed by Qdrant Cloud and Google Gemini.",
};

export default function RootLayout({
  children,
}: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
