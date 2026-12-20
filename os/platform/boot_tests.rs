// SPDX-License-Identifier: MIT
//! The image_metadata stage end to end.
#[path = "../../tools/native_input.rs"]
pub mod source_input;
extern crate std;

#[allow(unused_imports)]
use super::*;

// The `image_metadata` stage end to end: a real Image page and its directory
// in, one registered Instance out. Everything the stage needs is on the disk,
// so this proves the image_metadata stage without a machine.
mod image_stage {
    extern crate std;
    use super::source_input::InputHeader;
    use std::vec;
    use std::vec::Vec;

    // One isolated allocator pool owns both the registry lock and the RAM
    // backing the two boot tests. Drop it only after unregistering the Image.
    use crate::platform::objects::HostPool;

    fn put_u32(at: usize, v: u32, out: &mut [u8]) {
        out[at..at + 4].copy_from_slice(&v.to_le_bytes());
    }
    fn put_u64(at: usize, v: u64, out: &mut [u8]) {
        out[at..at + 8].copy_from_slice(&v.to_le_bytes());
    }

    /// A page the Image parser admits, plus the directory it names.
    /// The transport page and final-sector locator use the published layouts.
    fn image_page() -> (&'static [u8; 4096], &'static [u8], u64) {
        const DISK: u64 = 24576;
        // The directory starts at the aligned end of the program range and
        // runs to the end of the disk, so the trailing space is zero.
        const DIRECTORY: u64 = 16384;
        let mut page = [0u8; 4096];
        page[0..8].copy_from_slice(b"MOSNAT01");
        // Version, header bytes, tensor/program counts and attention settings.
        for (at, n) in [(8, 2), (12, 4096), (168, 1), (172, 1), (176, 2), (180, 4)] {
            put_u32(at, n, &mut page);
        }
        for (at, n) in [(16, DISK), (24, 4096), (32, 4096), (40, 8192), (48, 4096),
                        (56, 12288), (64, 4096)] {
            put_u64(at, n, &mut page);
        }
        let directory = std::boxed::Box::leak(vec![0u8; 512].into_boxed_slice());
        directory[..8].copy_from_slice(b"MOSNDS01");
        for (at, n) in [
            (8, 2), (12, 120), // version, header size
            (32, 1), (36, 8), (40, 512), (44, 1024), // family, layers, hidden, intermediate
            (48, 8), (52, 2), (56, 64), (60, 1000), (64, 0x3f80_0000), // heads, vocab, epsilon
            (68, 32), (72, 16), (76, 2), (80, 4), (84, 17), (88, 2), (92, 4), // bounds
            (96, 216), (100, 1), (104, 1), (108, 120), (112, 160), (116, 208), // table offsets
            (120, 226), (144, 32), (148, 64), // 32x64 tensor
            (160, 230), (164, 234), (192, 1), // one program
        ] { put_u32(at, n, directory); }
        for (at, n) in [(16, 512), (24, 77), (128, 4096), (136, 4096), (176, 12288), (184, 4096)] {
            put_u64(at, n, directory);
        }
        directory[216..222].copy_from_slice(b"model\0");
        directory[222..228].copy_from_slice(b"fwd\0w\0");
        directory[230..239].copy_from_slice(b"run\0main\0");
        let mut suffix = vec![0u8; 8192];
        suffix[..8].copy_from_slice(b"MOSFLS01");
        for (at, value) in [(8, 11), (44, 808), (72, 112), (76, 160), (80, 208),
                            (100, 296), (212, 296), (216, 224)] {
            put_u32(at, value, &mut suffix);
        }
        put_u64(16, DIRECTORY, &mut suffix);
        suffix[296..808].copy_from_slice(directory);
        suffix[808..814].copy_from_slice(b"model\0");
        suffix[8160..8168].copy_from_slice(b"MOSFLEND");
        put_u64(8168, DIRECTORY, &mut suffix);
        put_u64(8176, 814, &mut suffix);
        put_u32(8184, 1, &mut suffix);
        (
            std::boxed::Box::leak(std::boxed::Box::new(page)),
            std::boxed::Box::leak(suffix.into_boxed_slice()),
            DISK,
        )
    }

    /// A disk that is exactly one Image: the page at 0 and the directory at
    /// its declared offset. It records each read, so the test can prove the
    /// stage asks for the page first and then for what the page names.
    struct OneImage {
        page: &'static [u8; 4096],
        directory: &'static [u8],
        offset: u64,
        disk: u64,
        reads: Vec<(u64, usize)>,
    }
    impl OneImage {
        fn capacity(&self) -> u64 {
            self.disk
        }
        fn read(&mut self, offset: u64, out: &mut [u8]) -> crate::Result<()> {
            self.reads.push((offset, out.len()));
            let (data, skip) = if offset < 4096 {
                (self.page.as_slice(), offset)
            } else {
                (self.directory, offset.checked_sub(self.offset).ok_or(crate::Error::Invalid)?)
            };
            let start = data.get(skip as usize..).ok_or(crate::Error::Invalid)?;
            out.copy_from_slice(start.get(..out.len()).ok_or(crate::Error::Invalid)?);
            Ok(())
        }
    }

    /// Read the transport page, final-sector locator and its directory,
    /// then register the Image. Both caller buffers stay live through parsing.
    unsafe fn create_image_from(
        source: &mut OneImage,
        page: &mut [u8; crate::disk::nvme_device::HEADER],
        directory: &mut [u8],
    ) -> crate::Result<(u64, [u8; 256])> {
        let disk_bytes = source.capacity();
        source.read(0, page)?;
        InputHeader::parse(page, disk_bytes).map_err(crate::Error::from)?;
        source.read(disk_bytes - 512, &mut directory[..512])?;
        let range = crate::image::Directory::directory_range(&directory[..512], disk_bytes)?;
        if range.bytes as usize > directory.len() {
            return Err(crate::Error::Capacity);
        }
        source.read(range.offset, &mut directory[..range.bytes as usize])?;
        create_image(page, &directory[..range.bytes as usize], disk_bytes, crate::Policy::Deadline)
    }

    /// Register the Image declared by the transport page and common suffix.
    /// Both buffers stay live through the call; registration keeps no borrow.
    unsafe fn create_image(
        page: &[u8],
        directory: &[u8],
        disk_bytes: u64,
        policy: crate::Policy,
    ) -> crate::Result<(u64, [u8; 256])> {
        InputHeader::parse(page, disk_bytes).map_err(crate::Error::from)?;
        let image = crate::image::Directory::from_suffix(directory, disk_bytes)?;
        let bound = image.native.ok_or(crate::Error::Invalid)?;
        let envelope = bound.envelope();
        let name = bound.name();
        // The server's text binding is initialized in one place, by the
        // server root port the startup owner calls, which
        // runs for the Image a boot actually selects. A second copy here would
        // rebind the same component over the first, and only for the Images this
        // function happens to parse.
        let id = crate::engine::owner::create_from_image(&envelope, name, disk_bytes, policy, false)
            .map_err(|_| crate::Error::Invalid)?;
        let mut recorded = [0u8; 256];
        recorded[..name.len()].copy_from_slice(name);
        Ok((id, recorded))
    }

    #[test]
    fn the_stage_reads_the_page_then_the_directory_it_names() {
        let _pool = HostPool::new(16 << 20);
        let (page, directory, disk) = image_page();
        let mut source = OneImage {
            page,
            directory,
            offset: 16384,
            disk,
            reads: Vec::new(),
        };
        let mut header = [0u8; crate::disk::nvme_device::HEADER];
        let mut body = vec![0u8; 8192];
        unsafe {
            let (id, name) = create_image_from(&mut source, &mut header, &mut body)
                .expect("a disk holding one Image is enough");
            assert_eq!(&name[..5], b"model");
            assert_eq!(source.reads, vec![(0, 4096), (24064, 512), (16384, 8192)]);
            let instance = crate::engine::owner::registry::get(id).expect("it is registered");
            assert_eq!(instance.image().key(), 77);
            instance.quiesce().unwrap();
            instance.retire().unwrap();
            crate::engine::owner::registry::tests::destroy(id).unwrap();
        }
    }

    #[test]
    fn the_boot_creates_an_instance_from_a_page_and_a_directory() {
        let _pool = HostPool::new(16 << 20);
        let (page, directory, disk) = image_page();
        unsafe {
            let (id, name) = create_image(page, directory, disk, crate::Policy::Deadline)
                .expect("a page and its directory are all the boot has");
            // Registered and named by the Image rather than by the caller -
            // and not yet ready: this stage parses and binds, while readiness
            // follows the activation Step that copies the weights and opens
            // the channel.
            let instance = crate::engine::owner::registry::get(id).expect("it is registered");
            assert_eq!(&name[..5], b"model");
            assert_eq!(instance.image().key(), 77);
            assert_eq!(instance.image().bounds().max_batch, 2);
            assert_eq!(instance.policy, crate::Policy::Deadline);
            assert_eq!(
                instance.state(),
                crate::engine::objects::InstanceState::Activating
            );
            let instance = crate::engine::owner::registry::get(id).unwrap();
            instance.complete_activation();
            assert_eq!(
                instance.state(),
                crate::engine::objects::InstanceState::Ready
            );
            instance.quiesce().unwrap();
            instance.retire().unwrap();
            crate::engine::owner::registry::tests::destroy(id).unwrap();
            assert!(crate::engine::owner::registry::entries().next().is_none());
        }
    }
}
