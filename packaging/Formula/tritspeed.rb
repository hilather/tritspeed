class Tritspeed < Formula
  desc "TritSpeed v2: Direct-NVMe PLE, S3-FIFO expert engine, and hardware profiler CLI"
  homepage "https://github.com/hilather/tritspeed"
  url "https://github.com/hilather/tritspeed/archive/refs/tags/v2.0.0.tar.gz"
  # sha256 "<FILL_ON_RELEASE>" # Populate with `shasum -a 256` when tagging v2.0.0 release
  license "MIT"
  head "https://github.com/hilather/tritspeed.git", branch: "main"

  depends_on "numpy"
  depends_on "python@3.12"
  on_linux do
    depends_on "liburing"
  end

  def install
    # Build standalone Direct-IO + TSV5PLE2 + S3-FIFO native shared library
    cd "kernels" do
      if OS.mac?
        system "make", "direct_io", "INSTALL_NAME=#{opt_lib}/libts_direct_io.dylib"
        lib.install "build/libts_direct_io.dylib"
      else
        system "make", "direct_io"
        lib.install "build/libts_direct_io.so"
      end
    end

    # Install Auto-Hardware-Profiler CLI & lossless .tses v2 remux tool with Homebrew Python shebang
    python3 = Formula["python@3.12"].opt_bin/"python3.12"
    %w[tritspeed_cli.py tritspeed_pack_tses.py].each do |script|
      dst_name = script.sub(/\.py$/, "").tr("_", "-")
      inreplace "tools/#{script}", "#!/usr/bin/env python3", "#!#{python3}"
      bin.install "tools/#{script}" => dst_name
      chmod 0755, bin/dst_name
    end

    include.install "kernels/include/tritspeed_common.h"
    include.install "kernels/include/tritspeed_direct_io.h"
    include.install "kernels/include/tritspeed_tsv5_ple2.h"
  end

  test do
    system bin/"tritspeed-cli", "--self-test"
    system bin/"tritspeed-pack-tses", "--self-test"
  end
end
