import datetime
import ipaddress
import os
import socket
from typing import List, Tuple

from cryptography import x509
from cryptography.hazmat.backends import default_backend
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID


def _ip_priority(ip: str, primary: str = "") -> Tuple[int, int, str]:
    """Rank LAN IPs so real Wi-Fi/Ethernet addresses come before VPN/virtual adapters."""
    parts = ip.split(".")
    last_octet = int(parts[3]) if len(parts) == 4 and parts[3].isdigit() else 0

    # Virtual host-only / WSL / Hyper-V / VirtualBox bridges typically end in .1
    is_virtual_gateway = (
        ip.startswith("192.168.56.")
        or ip.startswith("172.") and last_octet == 1
        or ip.startswith("192.168.") and last_octet == 1
    )
    if is_virtual_gateway:
        tier = 4
    elif ip == primary and (ip.startswith("192.168.") or ip.startswith("10.")):
        tier = 0
    elif ip.startswith("192.168."):
        tier = 1
    elif ip.startswith("10."):
        tier = 2
    elif ip == primary:
        tier = 3
    else:
        tier = 5

    return (tier, 0 if ip == primary else 1, ip)


def get_local_ips() -> List[str]:
    """Return local IPv4 addresses sorted with the best Wi-Fi/LAN IP first."""
    ips = []
    primary = ""

    # Primary outbound IP via UDP socket trick (no packets sent)
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            s.connect(("8.8.8.8", 80))
            candidate = s.getsockname()[0]
            if candidate and not candidate.startswith("127."):
                primary = candidate
                ips.append(candidate)
        finally:
            s.close()
    except OSError:
        pass

    # Additional interfaces
    try:
        hostname = socket.gethostname()
        for info in socket.getaddrinfo(hostname, None, socket.AF_INET):
            ip = info[4][0]
            if ip and not ip.startswith("127.") and ip not in ips:
                ips.append(ip)
    except OSError:
        pass

    if not ips:
        return ["127.0.0.1"]

    ips.sort(key=lambda ip: _ip_priority(ip, primary))
    return ips


def ensure_self_signed_cert(
    cert_dir: str,
    ips: List[str],
) -> Tuple[str, str]:
    """Ensure a self-signed TLS cert/key covering all current LAN IPs exists."""
    os.makedirs(cert_dir, exist_ok=True)
    cert_path = os.path.join(cert_dir, "cert.pem")
    key_path = os.path.join(cert_dir, "key.pem")
    meta_path = os.path.join(cert_dir, "ips.txt")

    ip_signature = ",".join(sorted(set(ips)))
    if (
        os.path.exists(cert_path)
        and os.path.exists(key_path)
        and os.path.exists(meta_path)
    ):
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                if f.read().strip() == ip_signature:
                    return cert_path, key_path
        except OSError:
            pass

    key = rsa.generate_private_key(
        public_exponent=65537,
        key_size=2048,
        backend=default_backend(),
    )

    subject = issuer = x509.Name(
        [
            x509.NameAttribute(NameOID.COMMON_NAME, "PhoneCam Local"),
            x509.NameAttribute(NameOID.ORGANIZATION_NAME, "PhoneCam"),
        ]
    )

    san_entries = [
        x509.DNSName("localhost"),
        x509.IPAddress(ipaddress.IPv4Address("127.0.0.1")),
    ]
    for ip_str in ips:
        try:
            addr = ipaddress.IPv4Address(ip_str)
            entry = x509.IPAddress(addr)
            if entry not in san_entries:
                san_entries.append(entry)
        except ValueError:
            continue

    now = datetime.datetime.utcnow()
    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(days=1))
        .not_valid_after(now + datetime.timedelta(days=3650))
        .add_extension(
            x509.SubjectAlternativeName(san_entries),
            critical=False,
        )
        .sign(key, hashes.SHA256(), default_backend())
    )

    with open(key_path, "wb") as f:
        f.write(
            key.private_bytes(
                encoding=serialization.Encoding.PEM,
                format=serialization.PrivateFormat.TraditionalOpenSSL,
                encryption_algorithm=serialization.NoEncryption(),
            )
        )

    with open(cert_path, "wb") as f:
        f.write(cert.public_bytes(serialization.Encoding.PEM))

    with open(meta_path, "w", encoding="utf-8") as f:
        f.write(ip_signature)

    return cert_path, key_path
