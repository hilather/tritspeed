class Tritspeed < Formula
  desc "TritSpeed v2: Ternary & Lloyd-Max MoE inference engine with Direct-NVMe PLE & S3-FIFO offload"
  homepage "https://github.com/hilather/tritspeed"
  url "https://github.com/hilather/tritspeed/archive/refs/tags/v2.0.0.tar.gz"
  license "MIT"
  head "https://github.com/hilather/tritspeed.git", branch: "main"

  depends_on "cmake" => :build
  depends_on "python@3.12"
  on_linux do
    depends_on "liburing"
  end

  def install
    # Build standalone Direct-IO + TSV5PLE2 + S3-FIFO native shared library
    cd "kernels" do
      system "make", "direct_io"
      if OS.mac?
        lib.install "build/libts_direct_io.so" => "libts_direct_io.dylib"
      else
        lib.install "build/libts_direct_io.so"
      end
    end

    # Install Auto-Hardware-Profiler CLI & lossless .tses v2 remux tool
    bin.install "tools/tritspeed_cli.py" => "tritspeed-cli"
    bin.install "tools/tritspeed_pack_tses.py" => "tritspeed-pack-tses"
    chmod 0755, bin/"tritspeed-cli"
    chmod 0755, bin/"tritspeed-pack-tses"

    include.install "kernels/include/tritspeed_common.h"
    include.install "kernels/include/tritspeed_direct_io.h"
    include.install "kernels/include/tritspeed_tsv5_ple2.h"
  end

  test do
    system bin/"tritspeed-cli", "--self-test"
    system bin/"tritspeed-pack-tses", "--self-test"
  end
end
