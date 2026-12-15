import React, { useId, useRef, useState } from 'react';
import { Link2, Loader2, AlertCircle } from 'lucide-react';

interface YouTubeUrlFormProps {
  onSubmitUrl: (url: string) => Promise<void>;
  compact?: boolean;
  label?: string;
}

const YOUTUBE_ID_REGEX = /^[A-Za-z0-9_-]{11}$/;
const ALLOWED_HOSTS = new Set([
  'youtube.com',
  'www.youtube.com',
  'm.youtube.com',
  'music.youtube.com',
  'youtu.be',
  'www.youtu.be',
]);

function validateSingleYouTubeUrl(rawValue: string): string {
  const trimmed = rawValue.trim();
  if (!trimmed) {
    return 'Error: Enter a single YouTube video URL (e.g. https://www.youtube.com/watch?v=dQw4w9WgXcQ).';
  }

  let parsed: URL;
  try {
    parsed = new URL(trimmed);
  } catch {
    return 'Error: Enter a complete http(s) URL starting with https://.';
  }

  if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
    return 'Error: URL must use http:// or https://.';
  }

  const host = parsed.hostname.toLowerCase();
  if (!ALLOWED_HOSTS.has(host)) {
    return 'Error: URL must be from youtube.com or youtu.be.';
  }

  const parts = parsed.pathname.split('/').filter(Boolean);
  let videoId: string | null = null;

  if (host === 'youtu.be' || host === 'www.youtu.be') {
    videoId = parts[0] || null;
  } else if (parts[0] === 'playlist') {
    return 'Error: Playlist URLs are not supported yet; paste a single video URL.';
  } else if (parts[0] && ['shorts', 'live', 'embed', 'v'].includes(parts[0])) {
    videoId = parts[1] || null;
  } else if (parsed.pathname === '/watch' || parsed.pathname === '/watch/' || parts.length === 0) {
    videoId = parsed.searchParams.get('v');
  }

  if (!videoId || !YOUTUBE_ID_REGEX.test(videoId)) {
    return 'Error: Could not find an 11-character YouTube video ID in that URL.';
  }

  return '';
}

export const YouTubeUrlForm: React.FC<YouTubeUrlFormProps> = ({
  onSubmitUrl,
  compact = false,
  label = 'Or import a single YouTube video URL',
}) => {
  const inputId = useId();
  const hintId = useId();
  const errorId = useId();
  const statusId = useId();

  const inputRef = useRef<HTMLInputElement>(null);
  const [urlValue, setUrlValue] = useState('');
  const [hasInteracted, setHasInteracted] = useState(false);
  const [errorMessage, setErrorMessage] = useState('');
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [statusMessage, setStatusMessage] = useState('');

  const applyValidation = (value: string): string => {
    const err = validateSingleYouTubeUrl(value);
    if (inputRef.current) {
      inputRef.current.setCustomValidity(err);
    }
    setErrorMessage(err);
    return err;
  };

  const handleChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const next = e.target.value;
    setUrlValue(next);
    setHasInteracted(true);
    setStatusMessage('');

    // Clear existing error state as soon as the user edits toward valid input
    if (inputRef.current) {
      inputRef.current.setCustomValidity('');
    }
    if (errorMessage) {
      setErrorMessage('');
    }
  };

  const handleBlur = () => {
    if (!hasInteracted || urlValue.trim() === '') return;
    applyValidation(urlValue);
  };

  const handleSubmit = async (e: React.FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    if (isSubmitting) return;

    const err = applyValidation(urlValue);
    if (err) {
      setHasInteracted(true);
      inputRef.current?.focus();
      return;
    }

    setIsSubmitting(true);
    setErrorMessage('');
    setStatusMessage('');

    try {
      await onSubmitUrl(urlValue.trim());
      setUrlValue('');
      setHasInteracted(false);
      if (inputRef.current) {
        inputRef.current.setCustomValidity('');
      }
      setStatusMessage('Queued YouTube video ingestion.');
    } catch (errObj) {
      const msg =
        errObj instanceof Error && errObj.message
          ? errObj.message
          : 'Failed to queue YouTube ingestion.';
      const prefixed = msg.startsWith('Error:') ? msg : `Error: ${msg}`;
      if (inputRef.current) {
        inputRef.current.setCustomValidity(prefixed);
      }
      setErrorMessage(prefixed);
      inputRef.current?.focus();
    } finally {
      setIsSubmitting(false);
    }
  };

  const showError = Boolean(errorMessage);

  return (
    <form
      onSubmit={handleSubmit}
      noValidate
      className={
        compact
          ? 'bg-zinc-900/70 border border-zinc-800 rounded-xl p-3 space-y-2'
          : 'bg-zinc-900/50 border border-zinc-800 rounded-xl p-5 space-y-2'
      }
    >
      <div className="flex flex-col gap-1">
        <label htmlFor={inputId} className="text-sm font-medium text-zinc-200">
          {label}
        </label>
        <span id={hintId} className="text-xs text-zinc-400">
          Accepts single video links (youtube.com/watch?v=..., youtu.be/..., or /shorts/...). Pulls
          H.264 + AAC up to 720p.
        </span>
      </div>

      <div className="flex flex-col sm:flex-row gap-2.5 pt-1">
        <div className="relative flex-1">
          <Link2
            aria-hidden="true"
            className="w-4 h-4 text-zinc-400 absolute left-3.5 top-1/2 -translate-y-1/2 pointer-events-none"
          />
          <input
            ref={inputRef}
            id={inputId}
            name="youtubeUrl"
            type="url"
            required
            value={urlValue}
            onChange={handleChange}
            onBlur={handleBlur}
            inputMode="url"
            autoComplete="url"
            autoCorrect="off"
            autoCapitalize="none"
            spellCheck={false}
            enterKeyHint="go"
            placeholder="https://www.youtube.com/watch?v=..."
            aria-invalid={showError ? 'true' : 'false'}
            aria-describedby={showError ? `${hintId} ${errorId}` : hintId}
            className={`youtube-url-input w-full pl-10 pr-3 py-2 rounded-lg bg-zinc-950 border text-zinc-100 placeholder:text-zinc-600 transition-colors ${
              showError ? 'user-invalid-fallback border-red-500' : 'border-zinc-700/90'
            }`}
          />
        </div>

        <button
          type="submit"
          disabled={isSubmitting}
          className="min-h-12 px-4 py-2 rounded-lg bg-brand-500 hover:bg-brand-400 disabled:opacity-60 disabled:cursor-not-allowed text-zinc-950 font-semibold text-sm flex items-center justify-center gap-2 shrink-0 transition-colors"
        >
          {isSubmitting ? (
            <>
              <Loader2 className="w-4 h-4 animate-spin" />
              <span>Queueing...</span>
            </>
          ) : (
            <span>Import Video</span>
          )}
        </button>
      </div>

      {showError && (
        <p
          id={errorId}
          role="alert"
          className="text-xs text-red-400 flex items-center gap-1.5 pt-0.5"
        >
          <AlertCircle aria-hidden="true" className="w-3.5 h-3.5 shrink-0" />
          <span>{errorMessage}</span>
        </p>
      )}

      <div id={statusId} role="status" aria-live="polite" className="sr-only">
        {statusMessage}
      </div>
    </form>
  );
};

