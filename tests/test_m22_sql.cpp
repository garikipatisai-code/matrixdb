#include <cassert>
#include <iostream>
#include <sstream>
#include <fstream>
#include <string>
#include <vector>
#include "matrix_cli.hpp"
static bool has(const std::string& h, const std::string& n){return h.find(n)!=std::string::npos;}
static void write_csv(const std::string& p, const std::string& body){std::ofstream f(p);f<<body;}
static std::string run(CPUMockEngine& eng, const std::string& script){std::istringstream in(script);std::ostringstream out;matrix_repl(in,out,eng);return out.str();}
int main(){
CPUMockEngine eng;
write_csv("/tmp/m22_orders.csv","o_k1,o_k2,val\n1,10,100\n1,20,200\n2,10,300\n3,30,400\n");
write_csv("/tmp/m22_regions.csv","r_k1,r_k2,r_name\n1,10,alpha\n1,20,beta\n2,10,gamma\n");
std::string setup=".load /tmp/m22_orders.csv o_k1 u32 col0 header\n.load /tmp/m22_orders.csv o_k2 u32 col1 header\n.load /tmp/m22_orders.csv val u32 col2 header\n.load /tmp/m22_regions.csv r_k1 u32 col0 header\n";
setup+=".load /tmp/m22_regions.csv r_k2 u32 col1 header\n";
std::string o0=run(eng,setup+".quit\n");(void)o0;
std::string o1=run(eng,"SELECT SUM(val) WHERE o_k1 = 1 GROUP BY o_k2\n.quit\n");
assert(has(o1,"100")&&has(o1,"200"));
std::string o2=run(eng,"SELECT o_k1 ORDER BY o_k1 ASC LIMIT 2\n.quit\n");
assert(has(o2,"1"));
std::string o3=run(eng,"SELECT o_k1 ORDER BY o_k1 DESC LIMIT 2\n.quit\n");
assert(has(o3,"3")&&has(o3,"2"));
std::string o4=run(eng,"SELECT val, r_k1 LEFT JOIN o_k1 = r_k1\n.quit\n");
assert(has(o4,"400"));
std::string o5=run(eng,"SELECT val, r_k1 JOIN o_k1 = r_k1 AND o_k2 = r_k2\n.quit\n");
assert(has(o5,"100")&&has(o5,"300"));
std::cout<<"M22B_CLI_SQL_OK leftjoin+multikey+crosscol+order"<<std::endl;
return 0;
}
