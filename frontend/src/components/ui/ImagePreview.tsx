import { Image as ImageIcon, Info } from 'lucide-react';
import type { UploadedImageDetails } from '../../types';

interface ImagePreviewProps {
  image: UploadedImageDetails | null;
  captionTitle?: string;
  captionText?: string;
  className?: string;
}

export const ImagePreview: React.FC<ImagePreviewProps> = ({
  image,
  captionTitle = 'Selected Cover Carrier',
  captionText = 'This unmodified image will serve as the spatial carrier for LSB payload concealment.',
  className = '',
}) => {
  const formatFileSize = (bytes: number): string => {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  };

  if (!image) {
    return (
      <div
        className={`h-full min-h-[340px] flex flex-col items-center justify-center p-8 bg-white border border-[#E2E8F0] rounded-xl text-center ${className}`}
      >
        <div className="w-12 h-12 rounded-full bg-[#F8FAFC] border border-[#E2E8F0] flex items-center justify-center text-[#94A3B8] mb-3">
          <ImageIcon className="w-6 h-6 stroke-[1.5]" />
        </div>
        <h4 className="text-sm font-semibold text-[#111827]">Image Preview</h4>
        <p className="text-xs text-[#64748B] mt-1 max-w-xs leading-relaxed">
          Select or drop a cover image on the left to inspect its dimensions, capacity, and preview.
        </p>
      </div>
    );
  }

  const aspectRatio = (image.width / image.height).toFixed(2);
  const totalPixels = (image.width * image.height).toLocaleString();
  const maxCapacityBytes = Math.floor((image.width * image.height * 3) / 8);

  return (
    <div className={`bg-white border border-[#E2E8F0] rounded-xl overflow-hidden shadow-2xs flex flex-col ${className}`}>
      {/* Header bar */}
      <div className="px-4 py-3 bg-[#F8FAFC] border-b border-[#E2E8F0] flex items-center justify-between">
        <div className="flex items-center gap-2">
          <ImageIcon className="w-4 h-4 text-[#0F766E]" />
          <span className="text-xs font-semibold text-[#111827] truncate max-w-[220px]">
            {image.name}
          </span>
        </div>
        <span className="text-[11px] font-mono text-[#64748B] bg-white px-2 py-0.5 rounded border border-[#E2E8F0]">
          {image.format}
        </span>
      </div>

      {/* Main Image Container */}
      <div className="relative p-4 flex-1 flex items-center justify-center bg-[#F8FAFC]/50 min-h-[260px]">
        <img
          src={image.previewUrl}
          alt={image.name}
          className="max-h-[320px] w-auto max-w-full object-contain rounded-lg border border-[#E2E8F0] shadow-2xs"
        />
      </div>

      {/* Image Telemetry Specs */}
      <div className="p-4 border-t border-[#F1F5F9] bg-white">
        <div className="grid grid-cols-3 gap-2 py-1 text-center">
          <div className="p-2 bg-[#F8FAFC] rounded-lg border border-[#E2E8F0]">
            <div className="text-[10px] uppercase tracking-wider text-[#64748B] font-semibold">Dimensions</div>
            <div className="text-xs font-bold text-[#111827] mt-0.5">{image.width} × {image.height}</div>
          </div>
          <div className="p-2 bg-[#F8FAFC] rounded-lg border border-[#E2E8F0]">
            <div className="text-[10px] uppercase tracking-wider text-[#64748B] font-semibold">Raw File Size</div>
            <div className="text-xs font-bold text-[#111827] mt-0.5">{formatFileSize(image.sizeBytes)}</div>
          </div>
          <div className="p-2 bg-[#F8FAFC] rounded-lg border border-[#E2E8F0]">
            <div className="text-[10px] uppercase tracking-wider text-[#64748B] font-semibold">Max 1-LSB Capacity</div>
            <div className="text-xs font-bold text-[#0F766E] mt-0.5">{maxCapacityBytes.toLocaleString()} B</div>
          </div>
        </div>

        {/* Note Box */}
        <div className="mt-3 p-2.5 rounded-lg bg-[#F0FDFA] border border-[#CCFBF1] flex items-start gap-2">
          <Info className="w-3.5 h-3.5 text-[#0F766E] flex-shrink-0 mt-0.5" />
          <div className="text-[11px] text-[#134E4A] leading-relaxed">
            <span className="font-semibold">{captionTitle}:</span> {captionText} Total carrier elements: {totalPixels} px (Aspect ratio {aspectRatio}:1).
          </div>
        </div>
      </div>
    </div>
  );
};
