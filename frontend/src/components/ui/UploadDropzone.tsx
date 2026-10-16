import React, { useRef, useState } from 'react';
import { UploadCloud, FileImage, X, Check } from 'lucide-react';
import type { UploadedImageDetails } from '../../types';

interface UploadDropzoneProps {
  onImageSelected: (details: UploadedImageDetails | null) => void;
  selectedImage: UploadedImageDetails | null;
  acceptedFormats?: string;
  title?: string;
  subtitle?: string;
  className?: string;
}

export const UploadDropzone: React.FC<UploadDropzoneProps> = ({
  onImageSelected,
  selectedImage,
  acceptedFormats = 'image/png, image/jpeg, image/jpg, image/webp',
  title = 'Upload your cover image',
  subtitle = 'Choose a PNG or JPEG image up to 25 MB',
  className = '',
}) => {
  const [isDragging, setIsDragging] = useState(false);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const handleFileProcess = (file: File) => {
    if (!file.type.startsWith('image/')) {
      alert('Please select a valid image file (PNG or JPEG).');
      return;
    }

    const previewUrl = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => {
      onImageSelected({
        file,
        previewUrl,
        name: file.name,
        sizeBytes: file.size,
        width: img.naturalWidth,
        height: img.naturalHeight,
        format: file.type.replace('image/', '').toUpperCase(),
      });
    };
    img.src = previewUrl;
  };

  const handleDragOver = (e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(true);
  };

  const handleDragLeave = (e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(false);
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(false);
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      handleFileProcess(e.dataTransfer.files[0]);
    }
  };

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files.length > 0) {
      handleFileProcess(e.target.files[0]);
    }
  };

  const handleRemove = (e: React.MouseEvent) => {
    e.stopPropagation();
    if (selectedImage?.previewUrl) {
      URL.revokeObjectURL(selectedImage.previewUrl);
    }
    onImageSelected(null);
    if (fileInputRef.current) {
      fileInputRef.current.value = '';
    }
  };

  const formatFileSize = (bytes: number): string => {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  };

  return (
    <div className={`w-full ${className}`}>
      <input
        ref={fileInputRef}
        type="file"
        accept={acceptedFormats}
        onChange={handleFileChange}
        className="hidden"
      />

      {selectedImage ? (
        /* Selected State */
        <div className="p-4 bg-white rounded-xl border border-[#E2E8F0] shadow-2xs flex items-center justify-between gap-3">
          <div className="flex items-center gap-3 min-w-0">
            <div className="w-12 h-12 rounded-lg bg-[#F8FAFC] border border-[#E2E8F0] overflow-hidden flex-shrink-0 flex items-center justify-center">
              <img
                src={selectedImage.previewUrl}
                alt={selectedImage.name}
                className="w-full h-full object-cover"
              />
            </div>
            <div className="min-w-0">
              <div className="flex items-center gap-1.5">
                <span className="text-sm font-semibold text-[#111827] truncate max-w-[200px] sm:max-w-xs">
                  {selectedImage.name}
                </span>
                <span className="inline-flex items-center text-[10px] font-medium bg-emerald-50 text-emerald-700 px-1.5 py-0.5 rounded border border-emerald-200">
                  <Check className="w-2.5 h-2.5 mr-0.5" /> Ready
                </span>
              </div>
              <p className="text-xs text-[#64748B] mt-0.5">
                {selectedImage.width} × {selectedImage.height} px • {formatFileSize(selectedImage.sizeBytes)} • {selectedImage.format}
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              className="text-xs font-medium text-[#0F766E] hover:text-[#0D655E] px-2.5 py-1.5 rounded hover:bg-[#F0FDFA] transition-colors"
            >
              Change
            </button>
            <button
              type="button"
              onClick={handleRemove}
              className="p-1.5 text-[#94A3B8] hover:text-red-600 rounded hover:bg-red-50 transition-colors"
              title="Remove image"
              aria-label="Remove image"
            >
              <X className="w-4 h-4" />
            </button>
          </div>
        </div>
      ) : (
        /* Empty Upload Zone */
        <div
          onDragOver={handleDragOver}
          onDragLeave={handleDragLeave}
          onDrop={handleDrop}
          onClick={() => fileInputRef.current?.click()}
          className={`cursor-pointer p-6 sm:p-8 rounded-xl border-2 border-dashed transition-all duration-150 text-center flex flex-col items-center justify-center ${
            isDragging
              ? 'border-[#0F766E] bg-[#F0FDFA]'
              : 'border-[#CBD5E1] bg-[#F8FAFC]/60 hover:bg-[#F8FAFC] hover:border-[#94A3B8]'
          }`}
        >
          <div className="w-11 h-11 rounded-full bg-white border border-[#E2E8F0] shadow-2xs flex items-center justify-center text-[#0F766E] mb-3">
            <UploadCloud className="w-5 h-5" />
          </div>
          <h4 className="text-sm font-semibold text-[#111827]">{title}</h4>
          <p className="text-xs text-[#64748B] mt-1 max-w-xs">{subtitle}</p>
          <div className="mt-4">
            <span className="inline-flex items-center text-xs font-semibold px-3 py-1.5 rounded-md bg-white border border-[#CBD5E1] text-[#334155] shadow-2xs hover:bg-[#F1F5F9] transition-colors">
              <FileImage className="w-3.5 h-3.5 mr-1.5 text-[#64748B]" /> Browse Files
            </span>
          </div>
        </div>
      )}
    </div>
  );
};
