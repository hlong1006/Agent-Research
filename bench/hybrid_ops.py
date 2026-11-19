import argparse
from pathlib import Path

from services.maintenance import backup,restore,cleanup_orphan_blobs
from services.process_lock import ProcessLock
from storage.blobs import FileBlobStore
from storage.sqlite import SQLiteStore


def main():
    parser=argparse.ArgumentParser(description="Local hybrid maintenance. Stop the server first.")
    parser.add_argument("action",choices=["backup","restore","orphans"])
    parser.add_argument("--root",type=Path,default=Path("data/hybrid"))
    parser.add_argument("--destination",type=Path)
    parser.add_argument("--threads",type=Path,default=Path("data/threads"))
    parser.add_argument("--apply",action="store_true",help="Actually remove old unreferenced blobs")
    args=parser.parse_args()
    if args.action=="restore":
        if not args.destination:parser.error("--destination is required")
        restore(args.root,args.destination);print("Restore integrity check passed");return
    with ProcessLock(args.root/"research.lock"):
        store=SQLiteStore(args.root/"research.sqlite",FileBlobStore(args.root/"blobs"))
        if args.action=="backup":
            if not args.destination:parser.error("--destination is required")
            print(backup(store,args.destination,threads_dir=args.threads))
        else:print({"orphan_blobs":cleanup_orphan_blobs(store,dry_run=not args.apply),"dry_run":not args.apply})


if __name__=="__main__":main()
