#pragma once
#include <cstddef>
#include <string>
#include <sys/socket.h>
#include <unistd.h>

#if defined(MATRIX_USE_TLS)
#include <openssl/err.h>
#include <openssl/ssl.h>

struct TlsContext {
    SSL_CTX* ctx = nullptr;
    bool init(const std::string& cert, const std::string& key, std::string& err) {
        err.clear();
        const SSL_METHOD* m = TLS_server_method();
        if (!m) { err = "TLS_server_method failed"; return false; }
        ctx = SSL_CTX_new(m);
        if (!ctx) { err = "SSL_CTX_new failed"; return false; }
        if (SSL_CTX_set_min_proto_version(ctx, TLS1_2_VERSION) != 1) {
            err = "min_proto_version failed"; SSL_CTX_free(ctx); ctx = nullptr; return false;
        }
        if (SSL_CTX_use_certificate_file(ctx, cert.c_str(), SSL_FILETYPE_PEM) != 1) {
            err = "use_certificate_file failed"; SSL_CTX_free(ctx); ctx = nullptr; return false;
        }
        if (SSL_CTX_use_PrivateKey_file(ctx, key.c_str(), SSL_FILETYPE_PEM) != 1) {
            err = "use_PrivateKey_file failed"; SSL_CTX_free(ctx); ctx = nullptr; return false;
        }
        if (SSL_CTX_check_private_key(ctx) != 1) {
            err = "check_private_key failed"; SSL_CTX_free(ctx); ctx = nullptr; return false;
        }
        return true;
    }
    ~TlsContext() { if (ctx) { SSL_CTX_free(ctx); ctx = nullptr; } }
};

struct ConnIo {
    int fd = -1;
    SSL* ssl = nullptr; // null => plain
    // READ_STYLE_ASSUMED=recv (mirrors http_json.hpp ::recv(fd,buf,n,0))
    bool read_some(char* buf, int n, int& got) {
        got = 0;
        if (ssl) {
            const int r = SSL_read(ssl, buf, n);
            if (r <= 0) return false;
            got = r; return true;
        }
        const int r = (int)::recv(fd, buf, (size_t)n, 0);
        if (r <= 0) return false; // 0=closed, <0=error
        got = r; return true;
    }
    bool write_all(const char* p, size_t n) {
        for (size_t off = 0; off < n; ) {
            if (ssl) {
                const int w = SSL_write(ssl, p + off, (int)(n - off));
                if (w <= 0) return false;
                off += (size_t)w;
            } else {
                const ssize_t w = ::send(fd, p + off, n - off, MSG_NOSIGNAL);
                if (w <= 0) return false;
                off += (size_t)w;
            }
        }
        return true;
    }
    void shutdown_close() {
        if (ssl) { (void)SSL_shutdown(ssl); SSL_free(ssl); ssl = nullptr; }
        if (fd >= 0) { ::close(fd); fd = -1; }
    }
};

#else // MATRIX_USE_TLS not defined: stub (same API, no OpenSSL dep)

struct TlsContext {
    void* ctx = nullptr;
    bool init(const std::string&, const std::string&, std::string& err) {
        err = "TLS not compiled (MATRIX_USE_TLS not defined)";
        return false;
    }
    ~TlsContext() = default;
};

struct ConnIo {
    int fd = -1;
    void* ssl = nullptr; // null => plain
    bool read_some(char* buf, int n, int& got) {
        got = 0;
        const int r = (int)::recv(fd, buf, (size_t)n, 0);
        if (r <= 0) return false; // 0=closed, <0=error
        got = r; return true;
    }
    bool write_all(const char* p, size_t n) {
        for (size_t off = 0; off < n; ) {
            const ssize_t w = ::send(fd, p + off, n - off, MSG_NOSIGNAL);
            if (w <= 0) return false;
            off += (size_t)w;
        }
        return true;
    }
    void shutdown_close() { if (fd >= 0) { ::close(fd); fd = -1; } }
};

#endif // MATRIX_USE_TLS
