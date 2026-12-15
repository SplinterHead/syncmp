const ALLOWED_VIDEO_EXTENSIONS = new Set([
  '.mp4',
  '.mov',
  '.mkv',
  '.webm',
  '.avi',
]);

export interface ScannedFile {
  file: File;
  relativePath: string;
}

export function isVideoFile(filename: string): boolean {
  const dotIndex = filename.lastIndexOf('.');
  if (dotIndex === -1) return false;
  const ext = filename.slice(dotIndex).toLowerCase();
  return ALLOWED_VIDEO_EXTENSIONS.has(ext);
}

// FileSystem API typing definitions
interface FileSystemEntryLike {
  readonly isFile: boolean;
  readonly isDirectory: boolean;
  readonly name: string;
  readonly fullPath: string;
}

interface FileSystemFileEntryLike extends FileSystemEntryLike {
  file(
    successCallback: (file: File) => void,
    errorCallback?: (error: DOMException | Error) => void
  ): void;
}

interface FileSystemDirectoryReaderLike {
  readEntries(
    successCallback: (entries: FileSystemEntryLike[]) => void,
    errorCallback?: (error: DOMException | Error) => void
  ): void;
}

interface FileSystemDirectoryEntryLike extends FileSystemEntryLike {
  createReader(): FileSystemDirectoryReaderLike;
}

/**
 * Recursively scans a FileSystemEntry (File or Directory) from drag-and-drop.
 */
async function scanEntry(
  entry: FileSystemEntryLike,
  pathPrefix = ''
): Promise<ScannedFile[]> {
  if (entry.isFile) {
    const fileEntry = entry as FileSystemFileEntryLike;
    return new Promise((resolve) => {
      fileEntry.file(
        (file: File) => {
          const relativePath = pathPrefix ? `${pathPrefix}/${file.name}` : file.name;
          if (isVideoFile(file.name)) {
            resolve([{ file, relativePath }]);
          } else {
            resolve([]);
          }
        },
        () => resolve([]) // Gracefully handle unreadable files
      );
    });
  }

  if (entry.isDirectory) {
    const dirEntry = entry as FileSystemDirectoryEntryLike;
    const dirReader = dirEntry.createReader();
    const currentPrefix = pathPrefix ? `${pathPrefix}/${entry.name}` : entry.name;
    const entries: FileSystemEntryLike[] = [];

    // readEntries must be called repeatedly until it returns an empty array
    const readAllEntries = async (): Promise<FileSystemEntryLike[]> => {
      return new Promise((resolve) => {
        dirReader.readEntries(
          (results: FileSystemEntryLike[]) => {
            if (!results || results.length === 0) {
              resolve(entries);
            } else {
              entries.push(...results);
              readAllEntries().then(resolve);
            }
          },
          () => resolve(entries) // Gracefully resolve partial entries on error
        );
      });
    };

    try {
      const childEntries = await readAllEntries();
      const childScans = await Promise.all(
        childEntries.map((child) => scanEntry(child, currentPrefix))
      );
      return childScans.flat();
    } catch {
      return [];
    }
  }

  return [];
}

/**
 * Extracts all video files from a drop DataTransfer, traversing subdirectories.
 */
export async function getFilesFromDataTransfer(
  dataTransfer: DataTransfer
): Promise<ScannedFile[]> {
  const items = dataTransfer.items;

  // Fallback to dataTransfer.files if items are empty or not supported
  if (!items || items.length === 0) {
    return Array.from(dataTransfer.files)
      .filter((file) => isVideoFile(file.name))
      .map((file) => ({
        file,
        relativePath: file.webkitRelativePath || file.name,
      }));
  }

  const scanPromises: Promise<ScannedFile[]>[] = [];

  for (let i = 0; i < items.length; i++) {
    const item = items[i];
    if (item.kind !== 'file') continue;

    // Use webkitGetAsEntry if available for recursive directory traversal
    const entry =
      typeof (item as any).webkitGetAsEntry === 'function'
        ? ((item as any).webkitGetAsEntry() as FileSystemEntryLike | null)
        : null;

    if (entry) {
      scanPromises.push(scanEntry(entry));
    } else {
      const file = item.getAsFile();
      if (file && isVideoFile(file.name)) {
        scanPromises.push(
          Promise.resolve([
            {
              file,
              relativePath: file.webkitRelativePath || file.name,
            },
          ])
        );
      }
    }
  }

  const results = await Promise.all(scanPromises);
  return results.flat();
}

/**
 * Extracts video files from standard file input selection.
 */
export function getFilesFromInput(fileList: FileList): ScannedFile[] {
  return Array.from(fileList)
    .filter((file) => isVideoFile(file.name))
    .map((file) => ({
      file,
      relativePath: file.webkitRelativePath || file.name,
    }));
}
