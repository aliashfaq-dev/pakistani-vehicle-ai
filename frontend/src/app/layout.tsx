import type { Metadata } from "next";
import "./globals.css";
export const metadata: Metadata = { title: "Pakistani Vehicle AI", description: "Video-based vehicle analytics for Pakistani roads" };
export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) { return <html lang="en"><body>{children}</body></html>; }
